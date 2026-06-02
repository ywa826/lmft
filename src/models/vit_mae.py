"""Main code for executing the basic VIT architecture for videos."""
from typing import Any, Dict, Tuple, Optional
from sklearn.cluster import KMeans
import pytorch_lightning as L
import random
import ipdb
import math
from .static_token_utils import detect_motion_adaptive_batched
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
import torch
from torch import Tensor
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, ChainedScheduler
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.classification.accuracy import Accuracy
from torchvision.transforms import v2
#from src.models.static_token_utils import batched_find_idxs_to_keep
from src.models.tokenizer import Tokenizer
from src.models.tokenizer_utils import (RandomErasingConfig, TokenizerConfig)
from src.utils.model_utils import mae_load_state_dict
from src.models.mixup import Mixup
from src.models.random_erasing import RandomErasing
from src.models.optim_utils import *
from torchvision.transforms import ToPILImage, Compose, ToTensor, Normalize
import os
import cv2
import numpy as np
from torchvision.utils import make_grid
from datetime import datetime
from torch.profiler import profile, record_function, ProfilerActivity
from torch.utils.data import DataLoader, Dataset
import time
import torch
import torch.nn.functional as F
from torch import Tensor
import clip
from tqdm import tqdm
from src.utils.classes_map import get_classes
from torch.distributions import Normal, TransformedDistribution, SigmoidTransform
from PIL import Image

def get_model_state_dict(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu')

    if 'model' in ckpt:
        print("Detected 'model' key in checkpoint — using it.")
        return ckpt['model']
    elif 'state_dict' in ckpt:
        print("Detected 'state_dict' key in checkpoint — using it.")
        return ckpt['state_dict']
    else:
        print("No 'model' or 'state_dict' key found — assuming it's a raw state_dict.")
        return ckpt  # assume raw state_dict

class VITModule(L.LightningModule):
    def __init__(
        self,
        model: torch.nn.Module,
        batch_size: int = 24,
        optimizer: torch.optim.Optimizer = None,
        scheduler_cfg: CosineSchedulerConfig = None,
        tokenizer_cfg: TokenizerConfig = None,
        compile: bool = False,
        pretrain: Optional[str] = None,
        finetune: Optional[str] = None,
        log_dir: Optional[str] = None,
        domain_shift: bool = False,
        task: str = "",
        pseudo_label_path: str = None,
        inference: bool = False,
    ):
        super().__init__()
        self.automatic_optimization = False
        self.hparams.tokenizer_cfg = tokenizer_cfg
        self.register_buffer('policy_reward_baseline', torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("val_epoch_threshold", None)
        self.register_buffer("val_epoch_threshold_best", torch.tensor(0.0))

        self.hparams.optimizer = optimizer
        self.hparams.scheduler_cfg = scheduler_cfg
        self.pseudo_label_path = pseudo_label_path
        self.target_pseudo_labels = None # Initialize as None
    
        self.model = model
        
        self.domain_shift = domain_shift
        print(f"Domain shift: {self.domain_shift}")
        self.inference = inference
        self.batch_size = batch_size
        self.class_names = get_classes(task)
     
     
     
        self.avg_drop = 0.0
        if log_dir is not None:
            self.log_dir = log_dir
        else:
            self.log_dir = "./logs"
        
        self.log_file_path = os.path.join(self.log_dir, "epoch_metrics.txt")
        print(f"Logging metrics to {self.log_file_path}")
        self.drop_policy = self.hparams.tokenizer_cfg.drop_policy

        if pretrain is not None:
            state_dict = torch.load(pretrain, map_location="cpu") 
            if "module" in state_dict:
                state_dict = state_dict["module"]
            elif "state_dict" in state_dict:
        
                state_dict = state_dict["state_dict"]
                print("self.drop_policy: ", self.drop_policy)
                if self.drop_policy=='lmft':
                    mean = state_dict["tokenizer.policy.mean_logit"]
                    val_epoch_threshold_mean = torch.sigmoid(mean)
                    self.val_epoch_threshold_best.copy_(val_epoch_threshold_mean.detach())
                    print(f"Loaded best validation action threshold (mean): {self.val_epoch_threshold_best}")
                    self.val_epoch_threshold=val_epoch_threshold_mean
                  
                new_dict = dict()
                for k in state_dict:
                    if k.startswith("model."): 
                        new_key = k.replace("model.", "")
                        new_dict[new_key] = state_dict[k]
                state_dict = new_dict
            self.model.load_state_dict(state_dict, strict=False)
            
            
        elif finetune is not None:
            self._load_pretrained_ckpt(finetune)

        self.compile = compile
        
        self.val_criterion = torch.nn.CrossEntropyLoss()
    
        self.train_criterion = LabelSmoothingCrossEntropy(smoothing=0.1)
        
        self.setup_tokenizer()

        self.train_acc = Accuracy(task="multiclass", num_classes=model.num_classes)
        self.train_acc_trg = Accuracy(task="multiclass", num_classes=model.num_classes)
        self.train_top5_acc = Accuracy(task="multiclass", num_classes=model.num_classes, top_k=5)
        self.top1_acc = Accuracy(task="multiclass", num_classes=model.num_classes)
        self.top5_acc = Accuracy(task="multiclass", num_classes=model.num_classes, top_k=5)
        # self.test_acc = Accuracy(task="multiclass", num_classes=model.num_classes)
        self.best_val_acc = 0.0

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        # for tracking best so far validation accuracy
        self.val_acc_best = MaxMetric()
        
       
    def setup(self, stage: str):
        # We only need to do this when training starts
        if stage == 'fit' and self.pseudo_label_path:
            print(f"Loading pseudo-labels from {self.pseudo_label_path}...")
            
            target_dataset = self.trainer.datamodule.data_train_target
            if not target_dataset:
                print("Warning: Target dataset not found in datamodule. Cannot load pseudo-labels.")
                return
            
            num_target_samples = len(target_dataset)
            path_to_idx = {item[0]: i for i, item in enumerate(target_dataset.data_list)}
            ordered_labels = torch.zeros(num_target_samples, dtype=torch.long)
            
            try:
                with open(self.pseudo_label_path, 'r') as f:
                    for line in f:
                        path, label_str = line.strip().split()
                        label = int(label_str)
                        
                        # Find the correct index for this video path
                        if path in path_to_idx:
                            idx = path_to_idx[path]
                            ordered_labels[idx] = label
                        else:
                            print(f"Warning: Path '{path}' from pseudo-label file not found in target dataset.")
                            
            except FileNotFoundError:
                print(f"Error: Pseudo-label file not found at '{self.pseudo_label_path}'.")
                raise
            
       
            self.target_pseudo_labels = ordered_labels
            print(f"Successfully loaded {len(self.target_pseudo_labels)} pseudo-labels.")

    def log_epoch_metric_to_file(self, phase: str, metric_name: str, value: float):
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        if self.trainer.is_global_zero:
            with open(self.log_file_path, "a") as f:
                f.write(f"[{timestamp}] Epoch {self.current_epoch} - {phase}/{metric_name}: {value:.4f}\n")

    def setup_tokenizer(self) -> None:
        """
        Initialize tokenizer according to specified config.
        """
        self.transform = torch.nn.Sequential(
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        )
        # Move these to config
        mixup_fn = None
        random_erase_fn = None
        rand_aug_fn = None
        
        assert self.hparams.tokenizer_cfg is not None
        cfg = self.hparams.tokenizer_cfg

        if cfg.re_config is not None:
            random_erase_fn = RandomErasing(
                probability=cfg.re_config.probability,
                mode=cfg.re_config.mode,
                min_count=cfg.re_config.min_count,
                device=cfg.re_config.device
            )
 

        self.tokenizer = Tokenizer(drop_policy=self.drop_policy,
                                   drop_param=cfg.drop_param,
                                   embed_dims=self.model.embed_dims,
                                   transform=self.transform,
                                   num_frames=cfg.num_frames,
                                   mixup_fn=mixup_fn,
                                   random_erase_fn=random_erase_fn,
                                   rand_aug_fn=rand_aug_fn)
        
        # Have to use diff loss fn if we enable mixup.
        if self.tokenizer.mixup_fn is not None:
            self.train_criterion = SoftTargetCrossEntropy()

    def _load_pretrained_ckpt(self, ckpt_path: str) -> None:
    
        checkpoint_model = get_model_state_dict(ckpt_path)
        state_dict = self.model.state_dict()
        for k in ['head.weight', 'head.bias']:
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]
        all_keys = list(checkpoint_model.keys())
        new_dict = dict()
        for key in all_keys:
            if key.startswith('backbone.'):
                new_dict[key[9:]] = checkpoint_model[key]
            elif key.startswith('encoder.'):
                if key.startswith('encoder.norm'):
                    new_key = key.replace('encoder.norm', 'fc_norm')
                    new_dict[new_key] = checkpoint_model[key]
                else:
                    new_dict[key[8:]] = checkpoint_model[key]
            else:
                new_dict[key] = checkpoint_model[key]
        mae_load_state_dict(self.model, new_dict)
  

    def on_train_start(self) -> None:
       
        self.val_loss.reset()
        self.train_acc.reset()
        self.train_acc_trg.reset()
        self.train_top5_acc.reset()
        self.top1_acc.reset()
        self.top5_acc.reset()
        self.val_acc_best.reset()
        self.start_time = time.time() 
        print("Training has started!")
        

    def model_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor], return_features: bool = False, augment: bool = False, inference: bool = False, use_fixed_threshold: bool = False , fixed_val_threshold: float=-1.0 
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    
        frames = batch["frames"]
        targets = batch["label"]
        batch_size = frames.shape[0]
        output_dict = self.tokenizer(frames, targets, is_training=self.training, augment=augment, use_fixed_threshold=use_fixed_threshold, fixed_val_threshold=fixed_val_threshold)
    
        split_crops = output_dict["split_crops"]
        targets = output_dict["targets"]
        num_tokens = output_dict["num_tokens"]
        pos_embed = output_dict["pos_embeds"]
        policy_info = {
            "log_prob": output_dict.get("log_prob"),
            "action_threshold": output_dict.get("action_threshold")
        }
        token_mask = output_dict["token_mask"]
        if token_mask is not None:
            drop_ratio = 1.0 - token_mask.float().mean()
            if inference :
                total_tokens = token_mask.numel()            
                valid_tokens = token_mask.sum().item()     
     
        preds, features = self.model(split_crops, num_tokens, pos_embed, batch_size)

        if inference:
            return preds, targets, drop_ratio, total_tokens, valid_tokens
        return preds, targets, drop_ratio, policy_info
    


    def on_train_epoch_start(self):
        self.target_pseudo_labels = self.target_pseudo_labels.to(self.device)
            
    
    def training_step(self, batch, batch_idx):
        opt, opt_policy = self.optimizers()
        opt.zero_grad()

        if self.domain_shift:
            
            source = batch["source"]
            target = batch["target"]

            source_batch = {"frames": source["frames"], "label": source["label"]}
            source_preds, source_labels, drop_ratio_src, policy_info_src = self.model_step(source_batch, augment=True)
            if source_preds.shape[1] == 1 :
                source_preds = source_preds.squeeze(1)
            # ---------- Supervised loss ----------
            loss_ce = self.train_criterion(source_preds, source_labels)
            total_loss = loss_ce 

    
            # ---------- Target pass ----------
            dummy_labels = torch.zeros(target["frames"].size(0), dtype=torch.long, device=target["frames"].device)
            target_batch = {"frames": target["frames"], "label": dummy_labels}
            target_index = target["index"].to(self.device)
            target_labels = target['label'].to(self.device)
            target_preds, _, drop_ratio_tgt, policy_info_tgt = self.model_step(target_batch, augment = True)
            if target_preds.shape[1] == 1 :
                target_preds = target_preds.squeeze(1)
     

            # ---------- loss_u ----------
            
            pseudo_target = self.target_pseudo_labels[target_index] 
            loss_ps = self.train_criterion(target_preds, pseudo_target)

            total_loss = total_loss + 0.5 * loss_ps
            self.manual_backward(total_loss)
            opt.step()
      
    
            # ---------- Update policy ----------
            
            
            self.avg_drop = (drop_ratio_src + drop_ratio_tgt) / 2.0
  
            if self.drop_policy=='lmft':
                opt_policy.zero_grad()

                log_prob_src = policy_info_src.get("log_prob")
                log_prob_tgt = policy_info_tgt.get("log_prob")

   
                policy_loss_src, reward_src = self._calculate_policy_loss(loss_ce, drop_ratio_src, log_prob_src)
                policy_loss_tgt, reward_tgt = self._calculate_policy_loss(loss_ps, drop_ratio_tgt, log_prob_tgt)

        
                total_policy_loss = 0
                if policy_loss_src is not None:
                    total_policy_loss += policy_loss_src
                if policy_loss_tgt is not None:
                    total_policy_loss += policy_loss_tgt
                    
         
                if isinstance(total_policy_loss, torch.Tensor):
                    self.manual_backward(total_policy_loss)
                    opt_policy.step()
                    
                  
         
            pred_classes = F.softmax(source_preds, dim=-1)
            

            self.train_loss(total_loss)
            self.train_acc(pred_classes, source_labels)
            self.train_top5_acc(pred_classes, source_labels)

            self.log("train/loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True)
            self.log("train/top1_acc_src", self.train_acc, on_step=True, on_epoch=True, prog_bar=True)
         
            pred_classes_target =  F.softmax(target_preds, dim=-1)
            self.train_acc_trg(pred_classes_target, target_labels)
            self.log("train/top1_acc_trg", self.train_acc_trg, on_step=True, on_epoch=True, prog_bar=True)
            self.log("train/target_loss_ps", loss_ps, on_step=True, on_epoch=True, prog_bar=True)
            self.log("train/source_loss", loss_ce, on_step=True, on_epoch=True, prog_bar=True)
            
            if self.drop_policy=='lmft':
                self.log("train/policy_loss", total_policy_loss, on_step=True, on_epoch=True, prog_bar=True)
                self.log("train/action_threshold", policy_info_src['action_threshold'], on_step=True, on_epoch=False, prog_bar=True)


            return total_loss
       
    def on_train_epoch_end(self):
        self.train_acc.reset()  


    def on_train_end(self):
        end_time = time.time()
        total_training_time = end_time - self.start_time
        self.log_epoch_metric_to_file("training", "total_time", total_training_time)
        print(f"Total training time: {total_training_time:.2f} seconds")
        

    def on_validation_epoch_start(self):
        self.total_val_samples = 0
        self.val_start_time = time.perf_counter()
        self.total_val_tokens = 0
        self.total_val_valid_tokens = 0
        mean = self.tokenizer.policy.mean_logit
        std = torch.exp(self.tokenizer.policy.log_std)
        m = Normal(mean, std)
        samples = torch.sigmoid(m.sample((100,)))
        mean = self.tokenizer.policy.mean_logit
        val_epoch_threshold_mean = torch.sigmoid(mean)
        if (self.current_epoch == self.trainer.max_epochs) or self.inference:
            if self.drop_policy=='lmft':
                self.val_epoch_threshold = self.val_epoch_threshold_best
                print(f"Using best validation action threshold: {self.val_epoch_threshold_best}")
        else:
            self.val_epoch_threshold = samples.mean().detach()

    def validation_step(self, batch, batch_idx):
     
        self.total_val_samples += batch['frames'].shape[0]
    
            
        if self.inference:
            preds, targets, drop_ratio, total_tokens, valid_tokens = self.model_step(batch, augment=True, inference=self.inference, use_fixed_threshold=True, fixed_val_threshold=self.val_epoch_threshold_best )
            self.total_val_tokens += total_tokens
            self.total_val_valid_tokens += valid_tokens
        else:
            if (self.current_epoch == self.trainer.max_epochs):
            
                preds, targets, drop_ratio, policy_info = self.model_step(
                    batch,
                    use_fixed_threshold=True,
                    fixed_val_threshold=self.val_epoch_threshold_best

                )
            else:
                preds, targets, drop_ratio, policy_info = self.model_step(
                    batch,
                    use_fixed_threshold=True,
                    fixed_val_threshold=self.val_epoch_threshold

                )
            

        if preds.shape[1] == 1:
            preds = preds.squeeze(1)
        loss = self.val_criterion(preds, targets)
        preds = F.softmax(preds, dim=-1)
        

        self.val_loss(loss)
        self.top1_acc(preds, targets)
        self.log("val/top1_acc", self.top1_acc, on_step=False, on_epoch=True, prog_bar=True)


 
   
    def on_validation_epoch_end(self):
        val_top1 = self.top1_acc.compute().item()
        
        self.log_epoch_metric_to_file("val", "top1_acc", val_top1)
        self.top1_acc.reset()
        

        if self.inference:
            val_end_time = time.perf_counter()
            total_time = val_end_time - self.val_start_time
            self.log_epoch_metric_to_file("val", "total_tokens", self.total_val_tokens)
            self.log_epoch_metric_to_file("val", "valid_tokens", self.total_val_valid_tokens)
            print(f"Total tokens: {self.total_val_tokens}, Valid (kept) tokens: {self.total_val_valid_tokens}")

     
        if self.drop_policy=='lmft':
            if hasattr(self, "val_epoch_threshold") and self.val_epoch_threshold is not None:
                print(f"Validation action threshold: {self.val_epoch_threshold}")
                self.log_epoch_metric_to_file("val", "action_threshold", self.val_epoch_threshold)
                
        if val_top1 > self.best_val_acc:
            self.best_val_acc = val_top1
            self.val_epoch_threshold_best.copy_(self.val_epoch_threshold)
        self.log_epoch_metric_to_file("val", "best_acc", self.best_val_acc)

   

    def on_test_epoch_start(self):
        self.total_test_samples = 0
        self.test_start_time = time.perf_counter()
        self.total_test_tokens = 0
        self.total_test_valid_tokens = 0

    def test_step(self, batch, batch_idx):
        self.total_test_samples += batch['frames'].shape[0]
        B, num_views_T, H, W, C = batch["frames"].shape
        T=16
        num_views = num_views_T // T
        batch["frames"] = batch["frames"].view(B * num_views, T, H, W, C)
        preds, targets, drop_ratio, total_tokens, valid_tokens = self.model_step(
            batch,
            inference=True,
            use_fixed_threshold=True,
            fixed_val_threshold=self.val_epoch_threshold_best
        )

        self.total_test_tokens += total_tokens
        self.total_test_valid_tokens += valid_tokens


        preds = preds.view(B, num_views, -1) 
        preds = F.softmax(preds, dim=-1)
        preds = preds.mean(1) 

        self.top1_acc(preds, targets)
        self.top5_acc(preds, targets)
        self.log("test/top1_acc", self.top1_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/top5_acc", self.top5_acc, on_step=False, on_epoch=True, prog_bar=True)

     

    def on_test_epoch_end(self):
        test_top1 = self.top1_acc.compute().item()
        test_top5 = self.top5_acc.compute().item()
        self.top1_acc.reset()
        self.top5_acc.reset()

        self.log_epoch_metric_to_file("test", "top1_acc", test_top1)
        self.log_epoch_metric_to_file("test", "top5_acc", test_top5)

        test_end_time = time.perf_counter()
        total_time = test_end_time - self.test_start_time

        self.log_epoch_metric_to_file("test", "total_tokens", self.total_test_tokens)
        self.log_epoch_metric_to_file("test", "valid_tokens", self.total_test_valid_tokens)
        print(f"Total tokens: {self.total_test_tokens}, Valid (kept) tokens: {self.total_test_valid_tokens}")
      
    
    def _calculate_policy_loss(self, main_loss, drop_ratio, log_prob, alpha=1):
        if log_prob is None:
            return None, None

        # compute reward (higher is better)
        efficiency_cost = (1.0 - drop_ratio).detach()
        reward = (-10*main_loss.detach()) - alpha * efficiency_cost

        # compute advantage
        baseline = self.policy_reward_baseline
        advantage = (reward - baseline).detach()

        # policy loss
        policy_loss = -log_prob * advantage

        # Update baseline AFTER computing advantage
        with torch.no_grad():
            reward_t = reward.detach().to(self.policy_reward_baseline.device)
            self.policy_reward_baseline.mul_(0.9).add_(0.1 * reward_t)
            
        return policy_loss, reward.detach()

    def configure_optimizers(self):
        policy_params = list(self.tokenizer.policy.parameters())
        policy_param_ids = {id(p) for p in policy_params}
        main_params = [p for p in self.parameters() if id(p) not in policy_param_ids]

        optimizer_main = self.hparams.optimizer(main_params)
        optimizer_policy = self.hparams.optimizer(self.tokenizer.policy.parameters(), lr=1e-3)

        return [
            {"optimizer": optimizer_main},
            {"optimizer": optimizer_policy},
        ]
 