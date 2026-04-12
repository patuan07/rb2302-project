import torch
import torch.nn as nn # Added
from torch import Tensor # Added
from torch.utils.data import DataLoader
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import Resize, ToTensor
from torchvision.transforms.functional import to_pil_image
import matplotlib.pyplot as plt
import os
from einops import rearrange, repeat # Added
from einops.layers.torch import Rearrange # Added
from torchvision.models import vgg16, VGG16_Weights
import random

# --- Keep your class definitions (ViT, PatchEmbedding, etc.) here ---
# Ensure ResidualAdd, PreNorm, Attention, and FeedForward are also defined!
# ------------------------------------------------------------------
# 1. Masking helper (new – zero out random patches for inpainting)
# ------------------------------------------------------------------
def apply_patch_mask(images: torch.Tensor, num_masks=80, mask_size=9) -> torch.Tensor:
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

# 1. Setup
IMG_SIZE = 224
PATCH_SIZE = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = ViT(patch_size=16, img_size=224, emb_dim=256, n_layers=8, heads=8, dropout=0.1).to(DEVICE) # Match your trained emb_dim

from torchview import draw_graph
import torchvision.models as models

# 2. Generate the graph
# input_size should match your model's expected input (batch_size, channels, H, W)
model_graph = draw_graph(model, input_size=(1, 3, 224, 224))

# 3. Save the graph (works in Jupyter/Colab)
model_graph.visual_graph.render(filename='my_model_arch', format='png')

# 2. Load Checkpoint
checkpoint_path = 'inpainting_checkpoint_40.pth'
if os.path.exists(checkpoint_path):
    print(f"Loading weights from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
else:
    print("Warning: No checkpoint found. Showing untrained results.")

# 3. Data (Use a single transform class for simplicity)
class SimpleCompose:
    def __init__(self, size):
        self.resize = Resize((size, size))
        self.to_tensor = ToTensor()
    def __call__(self, img, target):
        return self.to_tensor(self.resize(img)), target
    
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

total_params = count_parameters(model)
print(f"Total Trainable Parameters: {total_params:,}")


dataset = OxfordIIITPet(root=".", download=True, transforms=SimpleCompose(IMG_SIZE))
dataloader = DataLoader(dataset, batch_size=5, shuffle=True)

# 4. Inference
inputs, _ = next(iter(dataloader))
inputs = inputs.to(DEVICE)
masked_inputs = apply_patch_mask(inputs)

with torch.no_grad():
    #with torch.cuda.amp.autocast():

    outputs = model(masked_inputs)

# 5. Save to Disk
def save_inference_plot(original, masked, reconstructed, num_samples=5):
    fig, axs = plt.subplots(num_samples, 3, figsize=(15, 5 * num_samples), squeeze=False)
    # The 'squeeze=False' argument above is the cleanest fix. 
    # It forces Matplotlib to always return a 2D array of axes.

    for i in range(num_samples):
        # Original
        axs[i, 0].imshow(to_pil_image(original[i]))
        axs[i, 0].set_title("Original")
        axs[i, 0].axis("off")
        
        # Masked
        axs[i, 1].imshow(to_pil_image(masked[i]))
        axs[i, 1].set_title("Masked Input")
        axs[i, 1].axis("off")
        
        # Reconstruction
        recon = torch.clamp(reconstructed[i], 0, 1)
        axs[i, 2].imshow(to_pil_image(recon))
        axs[i, 2].set_title("ViT Reconstruction")
        axs[i, 2].axis("off")
    
    plt.tight_layout()
    plt.savefig('inference_results.png')
    print(f"Successfully saved 'inference_results.png' with {num_samples} samples.")
    plt.close()

save_inference_plot(inputs.cpu(), masked_inputs.cpu(), outputs.cpu())

import torchvision.transforms as T
from PIL import Image

def test_external_images(file_paths):
    """
    Args:
        file_paths: List of strings, e.g., ['dog.webp', 'cat.jpg', 'pet.png']
    """
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        # T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # Uncomment if used!
    ])

    batch_tensors = []
    for path in file_paths:
        img = Image.open(path).convert('RGB')
        batch_tensors.append(transform(img))
    
    # Stack individual images into a single batch tensor (N, 3, 224, 224)
    img_batch = torch.stack(batch_tensors).to(DEVICE)

    # 3. Mask it
    masked_batch = apply_patch_mask(img_batch)

    # 4. Predict
    model.eval()
    with torch.no_grad():
        with torch.cuda.amp.autocast(): # Keep using AMP for speed
            outputs = model(masked_batch)

    # 5. Plot everything together
    save_inference_plot(img_batch.cpu(), masked_batch.cpu(), outputs.cpu(), num_samples=len(file_paths))

# --- HOW TO RUN ---
#my_test_images = ['smol_boat.png', 'smol_truck.png']
#test_external_images(my_test_images)