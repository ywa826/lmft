from typing import Tuple
import torch
import torch.nn.functional as F
import cv2
import numpy as np
from torch import nn
import ipdb
import torch
import torch.nn.functional as F

def detect_motion_adaptive_batched(
    x: torch.Tensor,
    patch: int,
    threshold: float = 0.1,
    tubelet_size: int = 2
) -> torch.Tensor:

    assert len(x.shape) == 5, "Input must be a 5D tensor [B, C, T, H, W]"
    x = x.float()

    frames = x.permute(0, 2, 1, 3, 4)
    B, T, C, H, W = frames.shape

    num_tubelets = T // tubelet_size
    effective_T = num_tubelets * tubelet_size
    frames = frames[:, :effective_T]  

    frames_grouped = frames.reshape(B, num_tubelets, tubelet_size, C, H, W)

    avg_tubelet_frames = frames_grouped.mean(dim=2)

    tubelet_diffs = torch.abs(avg_tubelet_frames[:, 1:] - avg_tubelet_frames[:, :-1])


    tubelet_diffs = tubelet_diffs.permute(0, 2, 1, 3, 4)

    pooled_diffs = F.avg_pool3d(tubelet_diffs, kernel_size=(1, patch, patch))

    energy = pooled_diffs.mean(1, keepdim=True)  
    energy = energy.squeeze(1)  
    energy_min = energy.amin(dim=(1, 2, 3), keepdim=True)
    energy_max = energy.amax(dim=(1, 2, 3), keepdim=True)
    energy = (energy - energy_min) / (energy_max - energy_min + 1e-6)
    energy = torch.cat([torch.ones((B, 1, energy.shape[2], energy.shape[3]), device=energy.device), energy], dim=1)

    motion_mask = energy > threshold  

    motion_mask = motion_mask.flatten(1)

    return motion_mask


