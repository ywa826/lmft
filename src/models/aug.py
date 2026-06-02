import torch
import torchvision.transforms.v2 as v2

# Define the image size you need for your model
IMG_SIZE = 224


augmentations = v2.Compose([
    v2.RandomResizedCrop(size=(IMG_SIZE, IMG_SIZE), scale=(0.6, 1.0), antialias=True),
    v2.RandomHorizontalFlip(p=0.5),
    v2.RandomRotation(degrees=30),
    v2.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10),
    v2.RandomGrayscale(p=0.2),
    v2.RandomApply([
        v2.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))
    ], p=0.5),

])

