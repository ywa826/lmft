import torch
from typing import Tuple

from einops import rearrange
from torch import Tensor
from torch import nn
from torchvision import tv_tensors
from torchvision.transforms import v2, InterpolationMode
#from pytorchvideo.transforms import RandAugment
from .aug import augmentations
import ipdb
from .mixup import Mixup
from .static_token_utils import detect_motion_adaptive_batched
from .random_erasing import RandomErasing
from torch.distributions import Normal, TransformedDistribution, SigmoidTransform

def get_sinusoid_encoding(n_position: int, embed_dims: int, base: int = 10000) -> Tensor:
    """Generate sinusoid encoding table.

    Sinusoid encoding is a kind of relative position encoding method came from
    Args:
        n_position (int): The length of the input token.
        embed_dims (int): The position embedding dimension.
    Returns:
        `torch.FloatTensor`: The sinusoid encoding table of size
        (1, n_position, embed_dims)
    """

    vec = torch.arange(embed_dims, dtype=torch.float64)
    vec = (vec - vec % 2) / embed_dims
    vec = torch.pow(base, -vec).view(1, -1)

    sinusoid_table = torch.arange(n_position).view(-1, 1) * vec
    sinusoid_table[:, 0::2].sin_()  # dim 2i
    sinusoid_table[:, 1::2].cos_()  # dim 2i+1

    sinusoid_table = sinusoid_table.to(torch.float32)

    return sinusoid_table.unsqueeze(0)




class Policy(nn.Module):
    def __init__(self, initial_threshold=0.01, init_log_std=-1.0):
        super().__init__()
        init_logit = torch.logit(torch.tensor(initial_threshold, dtype=torch.float32))
        self.mean_logit = nn.Parameter(init_logit) 
        self.log_std = nn.Parameter(torch.tensor(init_log_std, dtype=torch.float32))
     

    def forward(self):
        mean = self.mean_logit
        std = torch.exp(self.log_std).clamp(min=1e-4, max=1.0)
       
        base = Normal(mean, std)
        dist = TransformedDistribution(base, SigmoidTransform())

        sample = dist.sample()  
        log_prob = dist.log_prob(sample)
        return sample, log_prob

class Tokenizer(nn.Module):
    def __init__(self, 
                 drop_policy: str='lmft', 
                 drop_param: float=0.1,
                 num_frames: int=16,
                 tubelet_size: int=2,
                 patch_size: Tuple[int, int]=(16, 16),
                 frame_size: Tuple[int, int]=(224, 224),
                 transform: nn.Module=None,
                 embed_dims: int=768,
                 mixup_fn: Mixup=None,
                 random_erase_fn: RandomErasing=None,
                 rand_aug_fn=None) -> None:
        super().__init__()
        self.drop_policy = drop_policy

        self.policy = Policy(initial_threshold=drop_param) 
        self.drop_param = drop_param
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.patch_size = patch_size
        self.total_tokens= (num_frames // tubelet_size) * (frame_size[0] // patch_size[0]) * (frame_size[1] // patch_size[1])
        # assert self.total_tokens == 1568 # not compatible with no spatial patch
        self.embed_dims = embed_dims
        self.pos_embed = get_sinusoid_encoding(n_position=self.total_tokens, embed_dims=embed_dims)[0]
        self.length_embed = get_sinusoid_encoding(n_position=num_frames//tubelet_size, embed_dims=embed_dims, base=1000)[0]
        self.desired_shape = (num_frames // tubelet_size, frame_size[0] // patch_size[0], frame_size[1] // patch_size[1])
        self.rand_aug_fn = rand_aug_fn
        self.transform=transform
        self.mixup_fn = mixup_fn
        self.random_erase_fn = random_erase_fn
        self.aug_transform = torch.nn.Sequential(
            augmentations,
            *transform 
        )
     

    def collate_tokens(self, crops: torch.Tensor, 
                     token_mask: torch.Tensor 
                     ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    
        mask_bool = token_mask.bool()

        valid_tokens = crops[mask_bool]

        indices = torch.arange(self.total_tokens, device=crops.device).unsqueeze(0).expand_as(mask_bool)
        valid_indices = indices[mask_bool]
        valid_pos = self.pos_embed[valid_indices]

        num_valid_tokens_per_video = torch.sum(mask_bool, dim=1)
        
        return valid_tokens, num_valid_tokens_per_video, valid_pos
 


    def forward(self, frames, targets, is_training=False, augment=False, use_fixed_threshold=False, fixed_val_threshold=None):

        B, T, H, W, C = frames.shape

        if self.pos_embed.device != frames.device:
            self.pos_embed = self.pos_embed.to(frames.device)
            self.length_embed = self.length_embed.to(frames.device)

        frames = frames.reshape(B, -1, self.num_frames, H, W, C).flatten(0, 1)
        
        assert len(frames.shape) == 5
        B = frames.shape[0]
        frames = frames.permute(0, 1, 4, 2, 3)
        if self.transform is not None:
            if augment and is_training:
                frames = self.aug_transform(frames)
            else:
                frames = self.transform(frames)
        if is_training:
            if self.random_erase_fn is not None:
                frames = frames.transpose(1, 2)
                frames = self.random_erase_fn(frames)
                frames = frames.transpose(1, 2)
            if self.mixup_fn is not None and frames.shape[0] % 2 == 0:
                frames, targets = self.mixup_fn(frames, targets)


        split_crops = frames.transpose(1, 2)

        action_threshold, log_prob = torch.tensor(0.1), None 
        if is_training and self.drop_policy == 'lmft' :
            action_threshold, log_prob = self.policy()
        elif self.drop_policy == 'lmft':
            if use_fixed_threshold and (fixed_val_threshold is not None):
                action_threshold = fixed_val_threshold
             
        if self.drop_policy == 'lmft':
            token_mask = detect_motion_adaptive_batched(split_crops,
                                                        patch=self.patch_size[0],
                                                        threshold=action_threshold)                               
        else:
            token_mask = torch.ones((B, self.total_tokens), dtype=torch.bool)
            
        
        split_crops = rearrange(
            split_crops, 
            "b c (t p0) (h p1) (w p2) -> b (t h w) c p0 p1 p2",
            p0=self.tubelet_size,
            p1=self.patch_size[0],
            p2=self.patch_size[1],
        )


      
        split_crops, num_tokens, pos_embeds = self.collate_tokens(split_crops, token_mask)

        # Return output dict.
        output_dict = {}
        output_dict['split_crops'] = split_crops
        output_dict['num_tokens'] = num_tokens
        output_dict['pos_embeds'] = pos_embeds
        output_dict['targets'] = targets
        output_dict['token_mask'] = token_mask
        output_dict['frames'] = frames
        output_dict['log_prob'] = log_prob 
        output_dict['action_threshold'] = action_threshold 

        return output_dict