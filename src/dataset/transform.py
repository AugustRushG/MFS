
import torch
import torchvision.transforms.functional as TF
import random

class TemporalTransform:
    def __init__(self, transform):
        self.transform = transform
    
    def __call__(self, frames):
        # Apply the same transform to all frames in the sequence
        transformed_frames = []
        # Set a random seed to ensure consistency across the sequence
        seed = random.randint(0, 10000)  # different for each sample
        random.seed(seed)
        torch.manual_seed(seed)          # covers all torch-based transforms too
        for frame in frames:
            transformed_frame = self.transform(frame)  # Ensures same augmentations
            transformed_frames.append(transformed_frame)
        return transformed_frames
    


def random_patch_dropout(image, mask_size=64, fill=0):
    """
    Randomly masks out a square patch in the image.
    
    Args:
        image (Tensor): Image tensor of shape [C, H, W]
        mask_size (int): Size of the square patch to mask
        fill (int or float): Value to fill the dropped patch (e.g., 0)
        
    Returns:
        Tensor: Augmented image
    """
    C, H, W = image.shape
    if mask_size >= H or mask_size >= W:
        return image  # skip if too large

    top = random.randint(0, H - mask_size)
    left = random.randint(0, W - mask_size)

    image[:, top:top+mask_size, left:left+mask_size] = fill
    return image



class PatchDropoutTransform:
    def __init__(self, mask_size=64, prob=0.5, fill=0):
        self.mask_size = mask_size
        self.prob = prob
        self.fill = fill

    def __call__(self, img):
        if random.random() < self.prob:
            return random_patch_dropout(img, self.mask_size, self.fill)
        return img