import sys
sys.path.append('.')

import torch
import torch.utils.data
from torch import nn, optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

from models.cae import CAE
from utils.masking import apply_square_mask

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

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    for data, _ in loader:
        data   = data.to(device)
        masked = apply_square_mask(data, mask_size=10).to(device)
        optimizer.zero_grad()
        output = model(masked)
        loss   = criterion(output, data)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.size(0)
    return total_loss / len(loader.dataset)

def validate_epoch(model, loader, criterion):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for data, _ in loader:
            data   = data.to(device)
            masked = apply_square_mask(data, mask_size=10).to(device)
            output = model(masked)
            total_loss += criterion(output, data).item() * data.size(0)
    return total_loss / len(loader.dataset)

def get_test_mse(model, loader):
    model.eval()
    total, n = 0, 0
    with torch.no_grad():
        for data, _ in loader:
            data   = data.to(device)
            masked = apply_square_mask(data, mask_size=10).to(device)
            output = model(masked)
            total += ((output - data) ** 2).mean(dim=[1, 2, 3]).sum().item()
            n     += data.size(0)
    return total / n

# -------------------------------------------------------
# TO CHANGE: Edit this list to try different latent sizes
# -------------------------------------------------------
latent_sizes = [16, 64, 128, 256]

print('Latent sizes to test:', latent_sizes)
for lc in latent_sizes:
    total_latent_values = lc * 4 * 4
    n_params = sum(p.numel() for p in CAE(latent_channels=lc).parameters())
    print(f'  latent_channels={lc:4d} | latent values={total_latent_values:5d} | model params={n_params:,}')

epochs  = 50
results = {}  # latent_channels -> {'train': [...], 'val': [...], 'model': model, 'test_mse': float}

for lc in latent_sizes:
    print(f'\n=== Training CAE with latent_channels={lc} ===')
    model     = CAE(latent_channels=lc).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    train_losses, val_losses = [], []
    for epoch in range(1, epochs + 1):
        tl = train_epoch(model, train_loader, optimizer, criterion)
        vl = validate_epoch(model, val_loader, criterion)
        train_losses.append(tl)
        val_losses.append(vl)
        if epoch % 10 == 0 or epoch == 1:
            print(f'  Epoch {epoch:3d}/{epochs}  Train: {tl:.4f}  Val: {vl:.4f}')

    test_mse = get_test_mse(model, test_loader)
    print(f'  Final Test MSE: {test_mse:.6f}')

    results[lc] = {'train': train_losses, 'val': val_losses, 'model': model, 'test_mse': test_mse}
    torch.save(model.state_dict(), f'checkpoints/latent_{lc}.pth')

print('\nAll done!')

def compare_loss():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for lc, res in results.items():
        label = f'latent={lc} ({lc*16} vals)'
        axes[0].plot(res['train'], label=label)
        axes[1].plot(res['val'],   label=label, linestyle='--')

    axes[0].set_title('Training Loss'); axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('MSE'); axes[0].legend()
    axes[1].set_title('Validation Loss'); axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('MSE'); axes[1].legend()

    plt.suptitle('Latent Dimension Comparison — Loss Curves', fontsize=13)
    plt.tight_layout()
    plt.savefig('checkpoints/latent_loss_curves.png', dpi=150)
    plt.show()

def MSE():
    print('\n--- Final Test MSE Summary ---')
    for lc, res in results.items():
        print(f'  latent_channels={lc:4d}: {res["test_mse"]:.6f}')

    # Bar chart
    plt.figure(figsize=(7, 4))
    plt.bar([str(lc) for lc in results.keys()], [res['test_mse'] for res in results.values()], color='steelblue')
    plt.xlabel('Latent Channels')
    plt.ylabel('Test MSE')
    plt.title('Test MSE vs Latent Dimension')
    plt.tight_layout()
    plt.savefig('checkpoints/latent_mse_bar.png', dpi=150)
    plt.show()

def visual_comparison():
    test_images, _ = next(iter(test_loader))
    test_images    = test_images[:10].to(device)
    test_masked    = apply_square_mask(test_images, mask_size=10).to(device)

    n_rows = len(results) + 2
    plt.figure(figsize=(20, 2.2 * n_rows))

    row = 1
    for i in range(10):
        plt.subplot(n_rows, 10, i + 1)
        plt.imshow(denormalize(test_masked[i]).cpu().permute(1, 2, 0).clamp(0, 1))
        if i == 0: plt.ylabel('Masked\nInput', fontsize=8)
        plt.axis('off')
    row += 1

    for lc, res in results.items():
        res['model'].eval()
        with torch.no_grad():
            output = res['model'](test_masked)
        for i in range(10):
            plt.subplot(n_rows, 10, row * 10 - 10 + i + 1)
            plt.imshow(denormalize(output[i]).cpu().permute(1, 2, 0).clamp(0, 1))
            if i == 0: plt.ylabel(f'latent={lc}', fontsize=8)
            plt.axis('off')
        row += 1

    for i in range(10):
        plt.subplot(n_rows, 10, row * 10 - 10 + i + 1)
        plt.imshow(denormalize(test_images[i]).cpu().permute(1, 2, 0).clamp(0, 1))
        if i == 0: plt.ylabel('Original', fontsize=8)
        plt.axis('off')

    plt.suptitle('Latent Dimension Comparison — Visual Results', fontsize=13)
    plt.tight_layout()
    plt.savefig('checkpoints/latent_visual.png', dpi=150)
    plt.show()

# compare_loss()
# MSE()
# visual_comparison()