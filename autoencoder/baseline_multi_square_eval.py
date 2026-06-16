# =============================================================================
# baseline_multi_square_eval.py
#
# Stress-tests the baseline CAE model (trained on a single 10x10 square mask)
# by applying an increasing number of squares at test time.
#
# Produces:
#   checkpoints/baseline_multi_square_mse.png       -- MSE vs number of squares
#   checkpoints/baseline_multi_square_heatmap.png   -- per-image MSE heatmap
#   checkpoints/baseline_multi_square_visual.png    -- masked/predicted/original
#
# Usage:
#   Place this file inside the project/ folder, then run:
#       python baseline_multi_square_eval.py
#
# Requirements:
#   - models/cae.py and utils/masking.py must be present in the same folder
#   - A trained baseline checkpoint must exist at checkpoints/baseline_cae.pth
#     (run 01_baseline.ipynb first to generate it)
#   - CIFAR-10 must already be downloaded in ./data
#     (also handled by 01_baseline.ipynb)
# =============================================================================

import os
import sys
import numpy as np
import torch
import torch.utils.data
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# Make sure models/ and utils/ are importable when running from project root
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.cae import CAE
from utils.masking import apply_square_mask, apply_multiple_masks

# -----------------------------------------------------------------------------
# Config — edit these if needed
# -----------------------------------------------------------------------------
CHECKPOINT_PATH = 'checkpoints/baseline_cae.pth'
DATA_ROOT       = './data'
BATCH_SIZE      = 256
LATENT_CHANNELS = 128   # Must match what was used when training the baseline
N_TEST_IMAGES   = 10    # Number of test images to visualise
SAVE_DIR        = 'checkpoints'

# Square conditions: (display label, number of squares, square size in pixels)
# The first entry should always be the single-square baseline the model was trained on.
SQUARE_CONDITIONS = [
    ('1 square\n(trained on)', 1,  10),
    ('2 squares',              2,  10),
    ('4 squares',              4,  10),
    ('6 squares',              6,  10),
    ('8 squares',              8,  10),
]

CIFAR10_CLASSES = ['airplane', 'car', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def denormalize(tensor):
    """Convert from [-1, 1] back to [0, 1] for display."""
    return tensor * 0.5 + 0.5


def load_test_images(n):
    """Load CIFAR-10 test set and return the first n images and their labels."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    test_set    = datasets.CIFAR10(root=DATA_ROOT, train=False, download=False, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    images, labels = next(iter(test_loader))
    return images[:n], labels[:n]


def build_mask_fn(num_masks, mask_size):
    """Return the correct masking function for a given condition."""
    if num_masks == 1:
        return lambda x: apply_square_mask(x, mask_size=mask_size)
    else:
        return lambda x: apply_multiple_masks(x, num_masks=num_masks, mask_size=mask_size)


def run_inference(model, images, mask_fn, device):
    """Apply mask, run model, return (masked_images, outputs, per_image_mse, avg_mse)."""
    masked = mask_fn(images).to(device)
    with torch.no_grad():
        output = model(masked)
    mse_per_image = ((output - images.to(device)) ** 2).mean(dim=[1, 2, 3])
    avg_mse       = mse_per_image.mean().item()
    return masked, output, mse_per_image, avg_mse


# -----------------------------------------------------------------------------
# Plot 1: MSE vs number of squares (line chart)
# -----------------------------------------------------------------------------

def plot_mse_vs_squares(condition_results, save_dir):
    labels   = [r['label'].replace('\n', ' ') for r in condition_results]
    mse_vals = [r['avg_mse'] for r in condition_results]

    plt.figure(figsize=(8, 4))
    plt.plot(range(len(labels)), mse_vals, marker='o', color='steelblue',
             linewidth=2, markersize=8)
    plt.xticks(range(len(labels)), labels, fontsize=9)
    plt.ylabel('Average MSE')
    plt.xlabel('Mask Condition')
    plt.title('Baseline Model — MSE vs Number of Square Masks')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, 'baseline_multi_square_mse.png')
    plt.savefig(path, dpi=150)
    plt.show()
    print(f'Saved: {path}')


# -----------------------------------------------------------------------------
# Plot 2: Per-image MSE heatmap
# -----------------------------------------------------------------------------

def plot_mse_heatmap(condition_results, test_labels, save_dir):
    mse_matrix = np.array([
        [r['mse_per_image'][i].item() for i in range(len(test_labels))]
        for r in condition_results
    ])

    fig, ax = plt.subplots(figsize=(13, 4))
    im = ax.imshow(mse_matrix, cmap='YlOrRd', aspect='auto')

    ax.set_xticks(range(len(test_labels)))
    ax.set_xticklabels(
        [f'Img {i}\n({CIFAR10_CLASSES[test_labels[i]]})' for i in range(len(test_labels))],
        fontsize=8
    )
    ax.set_yticks(range(len(condition_results)))
    ax.set_yticklabels([r['label'].replace('\n', ' ') for r in condition_results], fontsize=9)
    ax.set_title('Per-Image MSE — Baseline Model Under Multiple Squares')

    for row in range(mse_matrix.shape[0]):
        for col in range(mse_matrix.shape[1]):
            ax.text(col, row, f'{mse_matrix[row, col]:.4f}',
                    ha='center', va='center', fontsize=7)

    plt.colorbar(im, ax=ax, label='MSE')
    plt.tight_layout()
    path = os.path.join(save_dir, 'baseline_multi_square_heatmap.png')
    plt.savefig(path, dpi=150)
    plt.show()
    print(f'Saved: {path}')


# -----------------------------------------------------------------------------
# Plot 3: Masked / Predicted / Original visual grid
# -----------------------------------------------------------------------------

def plot_visual_grid(condition_results, test_images, test_labels, save_dir):
    n_conditions = len(condition_results)
    n_rows       = n_conditions * 2 + 1   # masked + prediction per condition, + originals
    n_cols       = len(test_images)

    plt.figure(figsize=(20, 2.2 * n_rows))
    row = 1

    for r in condition_results:
        short_label = r['label'].replace('\n', ' ')

        # Masked input row
        for i in range(n_cols):
            plt.subplot(n_rows, n_cols, (row - 1) * n_cols + i + 1)
            plt.imshow(denormalize(r['masked'][i]).cpu().permute(1, 2, 0).clamp(0, 1))
            if i == 0:
                plt.ylabel(f'{short_label}\nMasked', fontsize=7)
            plt.axis('off')
        row += 1

        # Prediction row
        for i in range(n_cols):
            plt.subplot(n_rows, n_cols, (row - 1) * n_cols + i + 1)
            plt.imshow(denormalize(r['output'][i]).cpu().permute(1, 2, 0).clamp(0, 1))
            if i == 0:
                plt.ylabel(f'Predicted\nMSE={r["avg_mse"]:.4f}', fontsize=7)
            plt.title(f'{r["mse_per_image"][i].item():.4f}', fontsize=6)
            plt.axis('off')
        row += 1

    # Original images at the bottom
    for i in range(n_cols):
        plt.subplot(n_rows, n_cols, (row - 1) * n_cols + i + 1)
        plt.imshow(denormalize(test_images[i]).cpu().permute(1, 2, 0).clamp(0, 1))
        if i == 0:
            plt.ylabel('Original', fontsize=9)
        plt.title(CIFAR10_CLASSES[test_labels[i]], fontsize=7)
        plt.axis('off')

    plt.suptitle('Baseline Model — Degradation Under Multiple Square Masks', fontsize=13)
    plt.tight_layout()
    path = os.path.join(save_dir, 'baseline_multi_square_visual.png')
    plt.savefig(path, dpi=150)
    plt.show()
    print(f'Saved: {path}')


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # --- Load model ---
    if not os.path.exists(CHECKPOINT_PATH):
        print(f'\nERROR: Checkpoint not found at "{CHECKPOINT_PATH}".')
        print('Please run 01_baseline.ipynb first to train and save the baseline model.')
        sys.exit(1)

    model = CAE(latent_channels=LATENT_CHANNELS).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()
    print(f'Loaded baseline model from {CHECKPOINT_PATH}')

    # --- Load test images ---
    test_images, test_labels = load_test_images(N_TEST_IMAGES)
    test_images = test_images.to(device)
    print(f'Loaded {N_TEST_IMAGES} test images\n')

    # --- Run inference for each condition ---
    condition_results = []
    print('--- MSE per condition ---')
    for label, num_masks, mask_size in SQUARE_CONDITIONS:
        mask_fn = build_mask_fn(num_masks, mask_size)
        masked, output, mse_per_image, avg_mse = run_inference(model, test_images, mask_fn, device)
        condition_results.append({
            'label':         label,
            'num_masks':     num_masks,
            'masked':        masked,
            'output':        output,
            'mse_per_image': mse_per_image,
            'avg_mse':       avg_mse,
        })
        print(f'  {label.replace(chr(10), " "):25s}  Avg MSE: {avg_mse:.6f}')

    # --- Generate plots ---
    print('\nGenerating plots...')
    plot_mse_vs_squares(condition_results, SAVE_DIR)
    plot_mse_heatmap(condition_results, test_labels, SAVE_DIR)
    plot_visual_grid(condition_results, test_images, test_labels, SAVE_DIR)

    print('\nDone. All plots saved to checkpoints/')


if __name__ == '__main__':
    main()
