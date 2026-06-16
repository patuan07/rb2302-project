# -*- coding: utf-8 -*-
"""vision_transformer_inpainting.py

Modified from the original classification ViT for image INPAINTING.
- Core changes (all slight/minimal):
  - Added random PATCH masking (zero-out random patches in input image).
  - Changed model output from class logits → full reconstructed image (via patch de-projection + rearrange).
  - Ignore labels (self-supervised inpainting on OxfordIIITPet images).
  - Everything else (transformer blocks, patching, positional embeddings, etc.) is unchanged.
- Runs on Linux with: pip install torch torchvision einops matplotlib
  (use CUDA if available: device = "cuda" if torch.cuda.is_available() else "cpu")
"""

import torch
torch.cuda.empty_cache()
from torchvision.datasets import OxfordIIITPet
import matplotlib.pyplot as plt
from torchvision.transforms import Resize, ToTensor
from torchvision.transforms.functional import to_pil_image
from torch import nn
from einops.layers.torch import Rearrange
from einops import rearrange, repeat
from torch import Tensor
from torch.utils.data import DataLoader, random_split
import torch.optim as optim
import numpy as np
from torchvision.models import vgg16, VGG16_Weights
import random
import argparse

parser = argparse.ArgumentParser(description="A script to process names.")

parser.add_argument("--checkpoint", type=str, help="Name of checkpoint file you want to train from")

args = parser.parse_args()

if args.checkpoint:
    print(f"Starting from checkpoint: {args.checkpoint}")
    starting_checkpoint = args.checkpoint
else:
    print("No name was provided.")
    starting_checkpoint = ""

# ------------------------------------------------------------------
# 1. Masking helper (new – zero out random patches for inpainting)
# ------------------------------------------------------------------
def apply_patch_mask(images: torch.Tensor, num_masks=150, mask_size=11) -> torch.Tensor:
    """Zero-out random patches in the image (self-supervised inpainting)."""
    masked = images.clone()
    b, c, h, w = masked.shape
    # num_masks = random.randint(0, max_num_masks)
    # mask_size = random.randint(0, max_mask_size)
    
    for i in range(b):
        for _ in range(num_masks):
            x = random.randint(0, w - mask_size)
            y = random.randint(0, h - mask_size)
            masked[i, :, y:y + mask_size, x:x + mask_size] = -1.0
    return masked

# ------------------------------------------------------------------
# 2. Transforms & Dataset (unchanged, we just ignore labels)
# ------------------------------------------------------------------
to_tensor = [Resize((224, 224)), ToTensor()]

class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image = t(image)
        return image, target

def show_images(images, num_samples=40, cols=8, title=""):
    """Plots samples (used for original dataset preview)."""
    plt.figure(figsize=(15, 15))
    idx = int(len(images) / num_samples)
    for i, img in enumerate(images):
        if i % idx == 0:
            plt.subplot(int(num_samples / cols) + 1, cols, int(i / idx) + 1)
            plt.imshow(to_pil_image(img[0]))
            plt.axis("off")
    plt.suptitle(title)
    plt.show(block=False)
    plt.pause(3)
    plt.close()

# Load dataset (200 images per pet class)
dataset = OxfordIIITPet(root=".", download=True, transforms=Compose(to_tensor))
show_images(dataset, title="Original OxfordIIITPet samples")

# ------------------------------------------------------------------
# 3. PatchEmbedding (UNCHANGED)
# ------------------------------------------------------------------
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=3, patch_size=8, emb_size=128):
        super().__init__()
        self.patch_size = patch_size
        self.projection = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_size, p2=patch_size),
            nn.Linear(patch_size * patch_size * in_channels, emb_size)
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.projection(x)
        return x

# Quick test
sample_datapoint = torch.unsqueeze(dataset[0][0], 0)
print("Initial shape: ", sample_datapoint.shape)
embedding = PatchEmbedding()(sample_datapoint)
print("Patches shape: ", embedding.shape)

# ------------------------------------------------------------------
# 4. Transformer blocks (UNCHANGED – exactly as original)
# ------------------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, dim, n_heads, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.att = torch.nn.MultiheadAttention(embed_dim=dim,
                                               num_heads=n_heads,
                                               dropout=dropout)
        self.q = torch.nn.Linear(dim, dim)
        self.k = torch.nn.Linear(dim, dim)
        self.v = torch.nn.Linear(dim, dim)

    def forward(self, x):
        # Original code ignores q/k/v projections and uses built-in MultiheadAttention
        attn_output, _ = self.att(x, x, x)
        return attn_output

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

class FeedForward(nn.Sequential):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x

class PerceptualLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].eval()
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg.to(device)
        self.criterion = nn.L1Loss()
        
        # Add ImageNet normalization constants
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device))

    def forward(self, x, y):
        # Normalize both images before VGG sees them
        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std
        return self.criterion(self.vgg(x), self.vgg(y))

# ------------------------------------------------------------------
# 5. ViT model – SLIGHTLY MODIFIED for inpainting
# ------------------------------------------------------------------
class ViT(nn.Module):
    def __init__(self, ch=3, img_size=144, patch_size=4, emb_dim=32,
                 n_layers=6, dropout=0.1, heads=2):
        super(ViT, self).__init__()

        self.channels = ch
        self.height = img_size
        self.width = img_size
        self.patch_size = patch_size
        self.n_layers = n_layers

        # Patching (unchanged)
        self.patch_embedding = PatchEmbedding(in_channels=ch,
                                              patch_size=patch_size,
                                              emb_size=emb_dim)

        # Learnable parameters (unchanged – we keep CLS token even if unused for reconstruction)
        num_patches = (img_size // patch_size) ** 2
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, emb_dim))
        self.cls_token = nn.Parameter(torch.rand(1, 1, emb_dim))

        # Transformer Encoder (UNCHANGED)
        self.layers = nn.ModuleList([])
        for _ in range(n_layers):
            transformer_block = nn.Sequential(
                ResidualAdd(PreNorm(emb_dim, Attention(emb_dim, n_heads=heads, dropout=dropout))),
                ResidualAdd(PreNorm(emb_dim, FeedForward(emb_dim, emb_dim*4, dropout=dropout))))
            self.layers.append(transformer_block)

        # === INPAINTING CHANGE: reconstruction head (instead of classification head) ===
        #self.recon_head = nn.Linear(emb_dim, patch_size * patch_size * ch)
        self.recon_head = nn.Sequential(
            nn.Linear(emb_dim, emb_dim * 2),
            nn.GELU(),
            nn.LayerNorm(emb_dim * 2), # Keeps the math from exploding
            nn.Linear(emb_dim * 2, patch_size * patch_size * 3),
            #nn.Sigmoid() # Essential to keep pixels in [0, 1]
        )
        self.norm = nn.LayerNorm(emb_dim)

    def forward(self, img):
        # Get patch embeddings from (possibly masked) image
        x = self.patch_embedding(img)
        b, n, _ = x.shape

        # Add CLS token + positional embedding (unchanged)
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=b)
        x = torch.cat([cls_tokens, x], dim=1)
        x += self.pos_embedding[:, :(n + 1)]

        # Transformer layers (unchanged)
        for layer in self.layers:
            x = layer(x)

        # === INPAINTING CHANGE: reconstruct image from patch tokens ===
        patch_tokens = x[:, 1:, :]                     # ignore CLS token
        patch_tokens = self.norm(patch_tokens) # <--- ADD A FINAL NORM HERE
        #patches = self.recon_head(patch_tokens)        # back to flattened patch pixels
        patches = torch.sigmoid(self.recon_head(patch_tokens))

        # Rearrange back to full image shape (b, c, h, w)
        recon_img = rearrange(patches,
                              'b (h w) (p1 p2 c) -> b c (h p1) (w p2)',
                              h=self.height // self.patch_size,
                              w=self.width // self.patch_size,
                              p1=self.patch_size,
                              p2=self.patch_size,
                              c=self.channels)
        return torch.clamp(recon_img, 0, 1)


# ------------------------------------------------------------------
# 6. Training setup (modified for inpainting)
# ------------------------------------------------------------------
train_split = int(0.8 * len(dataset))
train, test = random_split(dataset, [train_split, len(dataset) - train_split])

train_dataloader = DataLoader(train, batch_size=64, shuffle=True, num_workers=10, pin_memory=True)
test_dataloader = DataLoader(test, batch_size=64, shuffle=True, num_workers=10, pin_memory=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = ViT(patch_size=16, img_size=224, emb_dim=256, n_layers=8, heads=8, dropout=0.1).to(device)
optimizer = optim.AdamW(model.parameters(), lr=0.0001)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
# --- Updated Loss Setup ---
l1_criterion = nn.L1Loss()
perceptual_criterion = PerceptualLoss(device)

best_test_loss = float('inf')

# Weight factors (you can tune these)
#lambda_l1 = 0.8
#lambda_percep = 0.2

print(model)

import os

checkpoint_path = starting_checkpoint

if os.path.exists(checkpoint_path):
    print("Loading checkpoint...")
    checkpoint = torch.load(checkpoint_path)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    train_loss_history = checkpoint['train_loss_history']
    test_loss_history = checkpoint['test_loss_history']
    best_test_loss = checkpoint.get('best_test_loss', float('inf'))
    print(f"Current best test loss to beat: {best_test_loss:.4f}")
    
    print(f"Resuming from epoch {start_epoch}")
else:
    print("No checkpoint found, training from scratch.")
    best_test_loss = float('inf')
    start_epoch = 0
    train_loss_history = []
    test_loss_history = []

num_masks=150
mask_size=11
# ------------------------------------------------------------------
# 7. Training loop (modified)
# ------------------------------------------------------------------
scaler = torch.cuda.amp.GradScaler()
for epoch in range(start_epoch, 400):
    # Phase Switch & Warmup Logic
    # ------------------------------------------------------------------
    #Phase 7: Dynamic number of masks and mask size
    if epoch >= 350:
        curr_lambda_l1, curr_lambda_percep = 0.5, 0.5
        for param_group in optimizer.param_groups:
            param_group['lr'] = 0.0004
        num_masks = random.randint(175, 300)
        mask_size = random.randint(9, 12)
        if epoch == 350:
            print("Randomizing masks")
            best_test_loss = float('inf')

    # Phase 6B: Extra Increase (Epoch 270-300)
    if epoch >= 270:
        curr_lambda_l1, curr_lambda_percep = 0.5, 0.5
        for param_group in optimizer.param_groups:
            param_group['lr'] = 0.0004
        num_masks = 200
        mask_size = 11
        if epoch == 270:
            print("Increasing to 200 11-px masks")
            best_test_loss = float('inf')

    # Phase 6A: High-Difficulty Fine-Tuning (Epoch 200-269)
    elif epoch >= 200:
        curr_lambda_l1, curr_lambda_percep = 0.6, 0.4
        for param_group in optimizer.param_groups:
            param_group['lr'] = 0.0004
        num_masks = 150
        mask_size = 11
        if epoch == 200:
            print("Increasing to 150 11-px masks")
            best_test_loss = float('inf')

    # Phase 5: Breaking Mosaic structure (Epoch 135-199)
    elif epoch >= 135:
        curr_lambda_l1, curr_lambda_percep = 0.6, 0.4
        for param_group in optimizer.param_groups:
            param_group['lr'] = 0.0004
        if epoch == 135:
            print("Shifting to 0.6/0.4 split to break mosaic")
            best_test_loss = float('inf')

    # Phase 4: Boosting up training (Epoch 110-134)
    elif epoch >= 110:
        curr_lambda_l1, curr_lambda_percep = 0.8, 0.2
        if 110 <= epoch <= 130:
            for param_group in optimizer.param_groups:
                param_group['lr'] = 0.0002

    # Phase 3: Full Refinement (Epoch 40-109)
    elif epoch >= 40:
        curr_lambda_l1, curr_lambda_percep = 0.8, 0.2

    # Phase 2: The Slow-Burn Warmup (Epoch 20-39)
    elif epoch >= 20:
        alpha = (epoch - 20) / 20.0 
        curr_lambda_l1 = 1.0 - (0.2 * alpha)
        curr_lambda_percep = 0.2 * alpha         
        
        # Set LR to 0.0001 for this phase
        for param_group in optimizer.param_groups:
            param_group['lr'] = 0.0001
            
        if epoch == 20:
            print(">>> Starting 20-epoch Perceptual Warmup (LR: 0.0001)...")
            best_test_loss = float('inf')
            # Initialize scheduler here
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)

    # Phase 1: Foundation (Epoch 0-19)
    else:
        curr_lambda_l1 = 1.0
        curr_lambda_percep = 0.0
        # Set LR to 0.001 for this phase
        for param_group in optimizer.param_groups:
            param_group['lr'] = 0.001

    current_lr = optimizer.param_groups[0]['lr']
    print(f"Currently training epoch {epoch + 1} | Learning rate: {current_lr:.6f}")
    epoch_losses = []
    model.train()
    for step, (inputs, _) in enumerate(train_dataloader):   # ignore labels
        inputs = inputs.to(device)                          # full original image = target
        # masked_inputs = apply_patch_mask(inputs, num_masks= num_masks, mask_size= mask_size)
        masked_inputs = apply_patch_mask(inputs)
        optimizer.zero_grad()

        with torch.cuda.amp.autocast():
            outputs = model(masked_inputs)                      # model sees masked image
            # Calculate both losses
            loss_pixel = l1_criterion(outputs, inputs)
            loss_feat = perceptual_criterion(outputs, inputs)

            # Total loss is a weighted sum
            loss = (curr_lambda_l1 * loss_pixel) + (curr_lambda_percep * loss_feat)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer) # Required when using AMP
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # Cap gradients
        scaler.step(optimizer)
        scaler.update()
        epoch_losses.append(loss.item())

    model.eval()
    epoch_test_losses = []
    with torch.no_grad():
        for inputs, _ in test_dataloader:
            inputs = inputs.to(device)
            # masked_inputs = apply_patch_mask(inputs, num_masks = num_masks, mask_size=mask_size)
            masked_inputs = apply_patch_mask(inputs)
            outputs = model(masked_inputs)
            t_loss = (curr_lambda_l1 * l1_criterion(outputs, inputs)) + \
                     (curr_lambda_percep * perceptual_criterion(outputs, inputs))
            epoch_test_losses.append(t_loss.item())
            
    # --- 1. Metrics & Scheduler ---
    avg_train_loss = np.mean(epoch_losses)
    train_loss_history.append(avg_train_loss)
    
    avg_test_loss = np.mean(epoch_test_losses)
    test_loss_history.append(avg_test_loss)
    
    #scheduler.step(avg_test_loss) # Adjusts LR based on test loss plateau

    # Scheduler Logic
    if epoch >= 40:
        # Avoid stepping during manual Phase 4 boost or at the very start of Phase 5/6
        # so the manual LR changes have time to work.
        if not (110 <= epoch <= 130) and epoch != 135 and epoch != 200:
            scheduler.step(avg_test_loss)
    else:
        # Re-enforce the warmup rates based on your specific request
        target_lr = 0.001 if epoch < 20 else 0.0001
        for param_group in optimizer.param_groups:
            param_group['lr'] = target_lr

    print(f">>> Epoch {epoch+1} | LR: {optimizer.param_groups[0]['lr']:.6f}")
    print(f"    Train Loss: {avg_train_loss:.4f} | Test Loss: {avg_test_loss:.4f}")

    # --- 2. Real-time Plotting (Every Epoch) ---
    plt.figure(figsize=(10, 5))
    
    # Create an x-axis range starting from 1
    epochs_range = range(1, len(train_loss_history) + 1)
    
    plt.plot(epochs_range, train_loss_history, label='Train Loss', color='blue')
    plt.plot(epochs_range, test_loss_history, label='Test Loss', color='orange')
    
    plt.title(f'Training Progress (Up to Epoch {epoch+1})')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_progress_plot.png')
    plt.close()

    # --- 3. Best Model & Regular Checkpointing ---
    # Prepare the data dictionary (reuse this for both save types)
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss_history': train_loss_history,
        'test_loss_history': test_loss_history,
        'best_test_loss': best_test_loss # Keeps track of the record
    }

    # A. Save "Best" if current test loss is the lowest ever seen
    if avg_test_loss < best_test_loss:
        best_test_loss = avg_test_loss
        checkpoint['best_test_loss'] = best_test_loss # Update before saving
        torch.save(checkpoint, 'best_model.pth')
        print(f"New Best Model saved to best_model.pth (Loss: {best_test_loss:.4f})")

    # B. Save "Current" backup every 5 epochs
    if (epoch + 1) % 5 == 0:
        torch.save(checkpoint, f'inpainting_checkpoint_{epoch+1}.pth')
        print(f"Periodic checkpoint saved at epoch {epoch+1}")

# ------------------------------------------------------------------
# 8. Final visualization of inpainting results
# ------------------------------------------------------------------
def show_inpaint_results(original, masked, reconstructed, num_samples=5):
    fig, axs = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    for i in range(num_samples):
        axs[i, 0].imshow(to_pil_image(original[i]))
        axs[i, 0].set_title("Original")
        axs[i, 0].axis("off")
        
        axs[i, 1].imshow(to_pil_image(masked[i]))
        axs[i, 1].set_title("Masked Input")
        axs[i, 1].axis("off")
        
        axs[i, 2].imshow(to_pil_image(reconstructed[i]))
        axs[i, 2].set_title("Inpainted")
        axs[i, 2].axis("off")
    plt.tight_layout()
    plt.savefig('final_inpainting_results.png')
    plt.close()
    print("Final result image saved as 'final_inpainting_results.png'")

# Take a few test images and show results
inputs, _ = next(iter(test_dataloader))
inputs = inputs[:5].to(device)                      # take 5 samples
masked_inputs = apply_patch_mask(inputs)

with torch.no_grad():
    outputs = model(masked_inputs)

show_inpaint_results(inputs.cpu(), masked_inputs.cpu(), outputs.cpu())
