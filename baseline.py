import sys
sys.path.append('.')  # So Python can find the models/ and utils/ folders

import torch
import torch.utils.data
from torch import nn, optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

from models.cae import CAE
from utils.masking import apply_square_mask

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# CIFAR-10 mean and std per channel (RGB), commonly used values
# Normalizes data to approximately [-1, 1]
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Download and load
full_train_dataset = datasets.CIFAR10(root='./data', train=True,  download=True, transform=transform)
test_dataset       = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

# Split full training set -> 45k train, 5k validation
train_dataset, val_dataset = torch.utils.data.random_split(full_train_dataset, [45000, 5000])

print(f'Train size : {len(train_dataset)}')
print(f'Val size   : {len(val_dataset)}')
print(f'Test size  : {len(test_dataset)}')
batch_size = 256  # CIFAR-10 is small; large batches train faster on GPU

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=4, pin_memory=True)
val_loader   = torch.utils.data.DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
test_loader  = torch.utils.data.DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

def denormalize(tensor):
    """Convert from [-1, 1] back to [0, 1] for display."""
    return tensor * 0.5 + 0.5

# Grab one batch to inspect
sample_images, sample_labels = next(iter(train_loader))
class_names = ['airplane','car','bird','cat','deer','dog','frog','horse','ship','truck']

masked_samples = apply_square_mask(sample_images, mask_size=10)

plt.figure(figsize=(16, 4))
for i in range(8):
    # Original
    plt.subplot(2, 8, i + 1)
    plt.imshow(denormalize(sample_images[i]).permute(1, 2, 0).clamp(0, 1))
    plt.title(class_names[sample_labels[i]], fontsize=8)
    plt.axis('off')
    
    # Masked
    plt.subplot(2, 8, i + 9)
    plt.imshow(denormalize(masked_samples[i]).permute(1, 2, 0).clamp(0, 1))
    plt.title('masked', fontsize=8)
    plt.axis('off')

plt.suptitle('Top: Original    Bottom: Masked Input', y=1.02)
plt.tight_layout()
plt.show()

model = CAE(latent_channels=128).to(device)
print(model)

total_params = sum(p.numel() for p in model.parameters())
print(f'\nTotal parameters: {total_params:,}')

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for data, _ in loader:
        data = data.to(device)
        masked = apply_square_mask(data, mask_size=10).to(device)

        optimizer.zero_grad()
        output = model(masked)
        loss = criterion(output, data)  # Reconstruct clean image
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * data.size(0)
    return total_loss / len(loader.dataset)


def validate_epoch(model, loader, criterion):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for data, _ in loader:
            data = data.to(device)
            masked = apply_square_mask(data, mask_size=10).to(device)
            output = model(masked)
            loss = criterion(output, data)
            total_loss += loss.item() * data.size(0)
    return total_loss / len(loader.dataset)

epochs    = 50
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

train_losses = []
val_losses   = []

for epoch in range(1, epochs + 1):
    train_loss = train_epoch(model, train_loader, optimizer, criterion)
    val_loss   = validate_epoch(model, val_loader, criterion)

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    if epoch % 10 == 0 or epoch == 1:
        print(f'Epoch {epoch:3d}/{epochs}  Train Loss: {train_loss:.4f}  Val Loss: {val_loss:.4f}')

# Save checkpoint
torch.save(model.state_dict(), 'checkpoints/baseline_cae.pth')
print('\nModel saved to checkpoints/baseline_cae.pth')

def plot_training_loss():
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, epochs + 1), train_losses, label='Train Loss')
    plt.plot(range(1, epochs + 1), val_losses,   label='Val Loss', linestyle='--')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training and Validation Loss — Baseline CAE')
    plt.legend()
    plt.tight_layout()
    plt.savefig('checkpoints/baseline_loss.png', dpi=150)
    plt.show()

def evaluate():
    
    model.eval()

    # Pick 10 images from the test set
    test_images, _ = next(iter(test_loader))
    test_images = test_images[:10].to(device)
    test_masked = apply_square_mask(test_images, mask_size=10).to(device)

    with torch.no_grad():
        test_output = model(test_masked)

    # Calculate average MSE on these 10 images
    mse_per_image = ((test_output - test_images) ** 2).mean(dim=[1, 2, 3])
    avg_mse = mse_per_image.mean().item()
    print(f'Average MSE on 10 test images: {avg_mse:.6f}')

    # Plot
    plt.figure(figsize=(20, 6))
    for i in range(10):
        # Masked input
        plt.subplot(3, 10, i + 1)
        plt.imshow(denormalize(test_masked[i]).cpu().permute(1, 2, 0).clamp(0, 1))
        if i == 0: plt.ylabel('Masked Input', fontsize=9)
        plt.axis('off')

        # Prediction
        plt.subplot(3, 10, i + 11)
        plt.imshow(denormalize(test_output[i]).cpu().permute(1, 2, 0).clamp(0, 1))
        if i == 0: plt.ylabel('Prediction', fontsize=9)
        plt.title(f'MSE\n{mse_per_image[i]:.4f}', fontsize=7)
        plt.axis('off')

        # Original
        plt.subplot(3, 10, i + 21)
        plt.imshow(denormalize(test_images[i]).cpu().permute(1, 2, 0).clamp(0, 1))
        if i == 0: plt.ylabel('Original', fontsize=9)
        plt.axis('off')

    plt.suptitle(f'Baseline CAE — Average MSE: {avg_mse:.6f}', fontsize=12)
    plt.tight_layout()
    plt.savefig('checkpoints/baseline_results.png', dpi=150)
    plt.show()

def MSE():
    model.eval()
    total_mse = 0
    n_samples = 0

    with torch.no_grad():
        for data, _ in test_loader:
            data   = data.to(device)
            masked = apply_square_mask(data, mask_size=10).to(device)
            output = model(masked)
            total_mse += ((output - data) ** 2).mean(dim=[1, 2, 3]).sum().item()
            n_samples += data.size(0)

    print(f'Average MSE across full test set ({n_samples} images): {total_mse / n_samples:.6f}')

#plot_training_loss()
#evaluate()
#MSE()