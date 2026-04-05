import sys
sys.path.append('.')

import torch
import torch.utils.data
from torch import nn, optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

from models.cae import CAE
from utils.masking import apply_square_mask, apply_random_size_square_mask, apply_multiple_masks

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

full_train = datasets.CIFAR10(root='./data', train=True,  download=False, transform=transform)
test_set   = datasets.CIFAR10(root='./data', train=False, download=False, transform=transform)
train_set, val_set = torch.utils.data.random_split(full_train, [45000, 5000])

batch_size   = 256
train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True,  num_workers=4, pin_memory=True)
val_loader   = torch.utils.data.DataLoader(val_set,   batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
test_loader  = torch.utils.data.DataLoader(test_set,  batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

criterion = nn.MSELoss()

def denormalize(t):
    return t * 0.5 + 0.5

def visualize_mask_strategies():
    sample_images, _ = next(iter(train_loader))
    sample_images    = sample_images[:5]

    mask_strategies = [
        ('Baseline (10x10)',        lambda x: apply_square_mask(x, mask_size=10)),
        ('Random-size square',      lambda x: apply_random_size_square_mask(x, min_size=5, max_size=16)),
        ('Multiple small masks',    lambda x: apply_multiple_masks(x, num_masks=4, mask_size=5)),
    ]

    n_strategies = len(mask_strategies)
    plt.figure(figsize=(15, 3 * (n_strategies + 1)))

    # Row 1: Originals
    for i in range(5):
        plt.subplot(n_strategies + 1, 5, i + 1)
        plt.imshow(denormalize(sample_images[i]).permute(1, 2, 0).clamp(0, 1))
        if i == 0: plt.ylabel('Original', fontsize=9)
        plt.axis('off')

    # One row per mask strategy
    for row, (name, mask_fn) in enumerate(mask_strategies, start=2):
        masked = mask_fn(sample_images)
        for i in range(5):
            plt.subplot(n_strategies + 1, 5, (row - 1) * 5 + i + 1)
            plt.imshow(denormalize(masked[i]).permute(1, 2, 0).clamp(0, 1))
            if i == 0: plt.ylabel(name, fontsize=8)
            plt.axis('off')

    plt.suptitle('Mask Strategies — Visual Comparison', fontsize=13)
    plt.tight_layout()
    plt.savefig('checkpoints/mask_strategies_preview.png', dpi=150)
    plt.show()

def train_epoch(model, loader, optimizer, criterion, mask_fn):
    model.train()
    total_loss = 0
    for data, _ in loader:
        data   = data.to(device)
        masked = mask_fn(data).to(device)
        optimizer.zero_grad()
        output = model(masked)
        loss   = criterion(output, data)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.size(0)
    return total_loss / len(loader.dataset)

def validate_epoch(model, loader, criterion, mask_fn):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for data, _ in loader:
            data   = data.to(device)
            masked = mask_fn(data).to(device)
            output = model(masked)
            total_loss += criterion(output, data).item() * data.size(0)
    return total_loss / len(loader.dataset)

def get_test_mse(model, loader, mask_fn):
    model.eval()
    total, n = 0, 0
    with torch.no_grad():
        for data, _ in loader:
            data   = data.to(device)
            masked = mask_fn(data).to(device)
            output = model(masked)
            total += ((output - data) ** 2).mean(dim=[1, 2, 3]).sum().item()
            n     += data.size(0)
    return total / n

# -------------------------------------------------------
# TO CHANGE MASKS: Edit the mask_fn lambdas below.
# You can also add new strategies by adding more entries.
# -------------------------------------------------------
mask_strategies = [
    ('Baseline (10x10)',     lambda x: apply_square_mask(x, mask_size=10)),
    ('Random-size square',   lambda x: apply_random_size_square_mask(x, min_size=5, max_size=16)),
    ('Multiple small masks', lambda x: apply_multiple_masks(x, num_masks=4, mask_size=5)),
]

epochs  = 50
results = {}

for name, mask_fn in mask_strategies:
    print(f'\n=== Training with mask: {name} ===')
    model     = CAE(latent_channels=128).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    train_losses, val_losses = [], []
    for epoch in range(1, epochs + 1):
        tl = train_epoch(model, train_loader, optimizer, criterion, mask_fn)
        vl = validate_epoch(model, val_loader, criterion, mask_fn)
        train_losses.append(tl)
        val_losses.append(vl)
        if epoch % 10 == 0 or epoch == 1:
            print(f'  Epoch {epoch:3d}/{epochs}  Train: {tl:.4f}  Val: {vl:.4f}')

    test_mse = get_test_mse(model, test_loader, mask_fn)
    print(f'  Final Test MSE: {test_mse:.6f}')

    results[name] = {'train': train_losses, 'val': val_losses, 'model': model, 'test_mse': test_mse, 'mask_fn': mask_fn}
    safe_name = name.replace(' ', '_').replace('(', '').replace(')', '').replace('x', 'x')
    torch.save(model.state_dict(), f'checkpoints/mask_{safe_name}.pth')

print('\nAll done!')

def loss_comparison():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, res in results.items():
        axes[0].plot(res['train'], label=name)
        axes[1].plot(res['val'],   label=name, linestyle='--')

    axes[0].set_title('Training Loss'); axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('MSE'); axes[0].legend()
    axes[1].set_title('Validation Loss'); axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('MSE'); axes[1].legend()
    plt.suptitle('Mask Strategy Comparison — Loss Curves', fontsize=13)
    plt.tight_layout()
    plt.savefig('checkpoints/mask_loss_curves.png', dpi=150)
    plt.show()

def MSE():
    print('\n--- Final Test MSE Summary ---')
    for name, res in results.items():
        print(f'  {name:30s}: {res["test_mse"]:.6f}')

def visual_comparison():
    # Fix the same 10 base images for a fair comparison
    test_images, _ = next(iter(test_loader))
    test_images    = test_images[:10].to(device)

    n_rows = len(results) * 2 + 1  # masked + prediction for each strategy, + original
    plt.figure(figsize=(20, 2.2 * n_rows))

    row = 1
    for name, res in results.items():
        test_masked = res['mask_fn'](test_images)
        res['model'].eval()
        with torch.no_grad():
            output = res['model'](test_masked)

        # Masked input row
        for i in range(10):
            plt.subplot(n_rows, 10, (row - 1) * 10 + i + 1)
            plt.imshow(denormalize(test_masked[i]).cpu().permute(1, 2, 0).clamp(0, 1))
            if i == 0: plt.ylabel(f'{name}\nMasked', fontsize=7)
            plt.axis('off')
        row += 1

        # Prediction row
        for i in range(10):
            plt.subplot(n_rows, 10, (row - 1) * 10 + i + 1)
            plt.imshow(denormalize(output[i]).cpu().permute(1, 2, 0).clamp(0, 1))
            if i == 0: plt.ylabel(f'{name}\nPrediction', fontsize=7)
            plt.axis('off')
        row += 1

    # Originals at the bottom
    for i in range(10):
        plt.subplot(n_rows, 10, (row - 1) * 10 + i + 1)
        plt.imshow(denormalize(test_images[i]).cpu().permute(1, 2, 0).clamp(0, 1))
        if i == 0: plt.ylabel('Original', fontsize=9)
        plt.axis('off')

    plt.suptitle('Mask Strategy Comparison — Visual Results', fontsize=13)
    plt.tight_layout()
    plt.savefig('checkpoints/mask_visual.png', dpi=150)
    plt.show()

# loss_comparison()
# MSE()
# visual_comparison()