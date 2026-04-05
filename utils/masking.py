import random
import torch


def apply_square_mask(images, mask_size=10):
    """
    Baseline mask: one fixed-size black square at a random location.
    The mask value is -1.0 to match the [-1, 1] normalization range.

    Args:
        images (Tensor): Batch of images, shape (B, C, H, W)
        mask_size (int): Side length of the square mask in pixels

    Returns:
        Tensor: Masked images, same shape as input
    """
    masked = images.clone()
    B, C, H, W = masked.shape
    for i in range(B):
        x = random.randint(0, W - mask_size)
        y = random.randint(0, H - mask_size)
        masked[i, :, y:y + mask_size, x:x + mask_size] = -1.0
    return masked


def apply_random_size_square_mask(images, min_size=5, max_size=16):
    """
    Alternative mask 1: square with a randomly chosen size each time.
    This forces the model to handle varying occlusion sizes.

    Args:
        images (Tensor): Batch of images, shape (B, C, H, W)
        min_size (int): Minimum side length
        max_size (int): Maximum side length

    Returns:
        Tensor: Masked images, same shape as input
    """
    masked = images.clone()
    B, C, H, W = masked.shape
    for i in range(B):
        mask_size = random.randint(min_size, max_size)
        x = random.randint(0, W - mask_size)
        y = random.randint(0, H - mask_size)
        masked[i, :, y:y + mask_size, x:x + mask_size] = -1.0
    return masked


def apply_multiple_masks(images, num_masks=4, mask_size=5):
    """
    Alternative mask 2: several smaller squares scattered across the image.
    This simulates speckle-type occlusion (e.g. rain, sensor noise).

    Args:
        images (Tensor): Batch of images, shape (B, C, H, W)
        num_masks (int): How many small squares to apply
        mask_size (int): Side length of each small square

    Returns:
        Tensor: Masked images, same shape as input
    """
    masked = images.clone()
    B, C, H, W = masked.shape
    for i in range(B):
        for _ in range(num_masks):
            x = random.randint(0, W - mask_size)
            y = random.randint(0, H - mask_size)
            masked[i, :, y:y + mask_size, x:x + mask_size] = -1.0
    return masked
