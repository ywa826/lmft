import os
import argparse
import torch
import clip
from torch.utils.data import DataLoader
from torchvision.transforms import ToPILImage
from tqdm import tqdm
import sys
from src.utils.classes_map import get_classes
from src.data.dataset import VideoDatasetSourceAndTarget, Dataset

def generate_labels(args):
    """
    Generates and saves pseudo-labels for a target dataset using CLIP,
    filtering them based on a confidence threshold.
    """
    # Allow dynamic device selection based on args or fallback to cuda/cpu
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Initializing CLIP model and preprocessor...")
    clip_model, clip_preprocess = clip.load(args.clip_model_name, device=device)
    clip_model.eval()

    print("Loading target dataset...")
    target_dataset = Dataset(
        metadata=args.metadata_path,
        mode='val' # Using 'val' mode ensures we get clean frames without random augmentations
    )
    
    target_loader = DataLoader(
        dataset=target_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=True,
    )

    print("Preparing text prompts for classification...")
    class_names = get_classes(args.dataset_name)
    print(f"classes: {class_names}")
    
    text_prompts = [f"a video of a person {c}" for c in class_names]
    text_tokens = clip.tokenize(text_prompts).to(device)
    
    with torch.no_grad():
        text_features = clip_model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    # Lists to store the final filtered results
    filtered_pseudo_label_results = []
    filtered_ground_truth_results = []
    
    # Variables for analysis
    total_samples_processed = 0
    samples_above_threshold = 0
    all_confidences = []
    
    pbar = tqdm(target_loader, desc="Generating and Filtering Pseudo-Labels")
    
    for batch in pbar:
        
        videos = batch["frames"] 
        video_paths = batch["video_path"] 
        ground_truth_labels = batch["label"]
        
        total_samples_processed += len(video_paths)
        
        with torch.no_grad():
            shape = videos.shape
            if len(shape) == 5:
                # Handle (B,T,H,W,C)
                if shape[-1] in [1, 3, 4]:  
                    b, t, h, w, c = shape
                    videos_reshaped = videos.reshape(b*t, h, w, c)
                    pil_images = [ToPILImage()(img.permute(2, 0, 1)) for img in videos_reshaped]
                
                # Handle (B,T,C,H,W)
                elif shape[2] in [1, 3, 4]:
                    b, t, c, h, w = shape
                    videos_reshaped = videos.reshape(b*t, c, h, w)
                    pil_images = [ToPILImage()(img) for img in videos_reshaped]
                else:
                    raise ValueError(f"Unrecognized video channel dimension in shape: {shape}")
            else:
                raise ValueError(f"Expected 5D tensor, got {shape}")

       
            processed_images = torch.stack([clip_preprocess(p) for p in pil_images]).to(device)

            image_features = clip_model.encode_image(processed_images)
            image_features = image_features.view(b, t, -1)
            
            # Average features across the time dimension for the video
            video_features = image_features.mean(dim=1)
            video_features /= video_features.norm(dim=-1, keepdim=True)

            similarity = (clip_model.logit_scale.exp() * video_features @ text_features.T).softmax(dim=-1)
            
            # Get the confidence and the pseudo-label
            confidence, pseudo_labels = torch.max(similarity, dim=1)
            all_confidences.extend(confidence.cpu().numpy().tolist())

            # Create a boolean mask for samples that meet the confidence threshold
            mask = confidence > args.confidence_threshold
            samples_above_threshold += mask.sum().item()
            
            if mask.any():
                cpu_mask = mask.cpu()
              
                filtered_pl = pseudo_labels[mask].cpu().numpy()
                filtered_gtl = ground_truth_labels[cpu_mask].numpy()
                filtered_paths = [path for i, path in enumerate(video_paths) if cpu_mask[i]]

                for path, plabel in zip(filtered_paths, filtered_pl):
                    filtered_pseudo_label_results.append(f"{path} {plabel}")
                
                for path, gtlabel in zip(filtered_paths, filtered_gtl):
                    filtered_ground_truth_results.append(f"{path} {gtlabel}")

    

  
    with open(args.output_pseudo_path, 'w') as f:
        f.write('\n'.join(filtered_pseudo_label_results))

    with open(args.output_filtered_gt_path, 'w') as f:
        f.write('\n'.join(filtered_ground_truth_results))
    
    print("\n Pseudo-labeling and filtering complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate and Filter CLIP Pseudo-Labels for a Video Dataset")
    
    # --- Input and Model Arguments ---
    parser.add_argument('--metadata_path', type=str, required=True, help='Path to the metadata file for the target dataset.')
    parser.add_argument('--dataset_name', type=str, required=True, help='Dataset name (e.g., "dailyda") for loading class names.')
    parser.add_argument('--clip_model_name', type=str, default='ViT-B/16', help='Name of the CLIP model to use.')

    # --- Output Path Arguments ---
    parser.add_argument('--output_pseudo_path', type=str, required=True, help='Path to save the filtered pseudo-labels.')
    parser.add_argument('--output_filtered_gt_path', type=str, required=True, help='Path to save the ground-truth labels of the filtered dataset.')
    # --- Processing Arguments ---
    parser.add_argument('--confidence_threshold', type=float, default=0.8, help='Minimum confidence to keep a pseudo-label.')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for processing.')
    parser.add_argument('--num_workers', type=int, default=24, help='Number of worker threads for the DataLoader.')
    
    # --- Hardware Arguments ---
    parser.add_argument('--device', type=str, default='cuda', help='Device to use (e.g., "cuda:0", "cuda:1", "cpu").')
    
    args = parser.parse_args()
    generate_labels(args)

