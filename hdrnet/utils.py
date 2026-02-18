"""
HDRNet Utility Functions
Image loading, saving, metrics, and visualization utilities.
"""

import os
import cv2
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt


def load_image(path, size=None, use_opencv=True):
    """
    Load an image from disk.
    
    Args:
        path: Path to image file
        size: Optional (H, W) to resize to
        use_opencv: Use OpenCV (True) or PIL (False)
    
    Returns:
        numpy array (H, W, 3) in RGB format, float [0, 1]
    """
    if use_opencv:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not load image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img = Image.open(path).convert('RGB')
        img = np.array(img)
    
    img = img.astype(np.float32) / 255.0
    
    if size is not None:
        if isinstance(size, int):
            size = (size, size)
        img = cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
    
    return img


def save_image(img, path, quality=95):
    """
    Save an image to disk.
    
    Args:
        img: numpy array (H, W, 3) or tensor (3, H, W), values in [0, 1]
        path: Output path
        quality: JPEG quality (for .jpg files)
    """
    if isinstance(img, torch.Tensor):
        img = tensor_to_numpy(img)
    
    # Clip to valid range
    img = np.clip(img, 0, 1)
    
    # Convert to uint8
    img_uint8 = (img * 255).astype(np.uint8)
    
    # Convert RGB to BGR for OpenCV
    img_bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
    
    # Save based on extension
    ext = os.path.splitext(path)[1].lower()
    if ext in ['.jpg', '.jpeg']:
        cv2.imwrite(path, img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    elif ext == '.png':
        cv2.imwrite(path, img_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    else:
        cv2.imwrite(path, img_bgr)


def tensor_to_numpy(tensor):
    """
    Convert a tensor to numpy array.
    
    Args:
        tensor: (C, H, W) or (B, C, H, W) tensor
    
    Returns:
        numpy array (H, W, C) or (B, H, W, C)
    """
    if tensor.dim() == 4:
        # Batch of images
        tensor = tensor.detach().cpu()
        return tensor.permute(0, 2, 3, 1).numpy()
    elif tensor.dim() == 3:
        # Single image
        tensor = tensor.detach().cpu()
        return tensor.permute(1, 2, 0).numpy()
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got {tensor.dim()}D")


def numpy_to_tensor(img, device='cpu'):
    """
    Convert numpy image to tensor.
    
    Args:
        img: numpy array (H, W, C) in [0, 1]
        device: Target device
    
    Returns:
        tensor (1, C, H, W)
    """
    if img.ndim == 2:
        img = img[:, :, np.newaxis]
    
    tensor = torch.from_numpy(img.transpose(2, 0, 1)).float()
    tensor = tensor.unsqueeze(0)  # Add batch dimension
    return tensor.to(device)


def compute_psnr(pred, target, max_val=1.0):
    """
    Compute Peak Signal-to-Noise Ratio.
    
    Args:
        pred: Predicted image (tensor or numpy)
        target: Target image (tensor or numpy)
        max_val: Maximum pixel value
    
    Returns:
        PSNR value in dB
    """
    if isinstance(pred, torch.Tensor):
        pred = tensor_to_numpy(pred)
    if isinstance(target, torch.Tensor):
        target = tensor_to_numpy(target)
    
    mse = np.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')
    
    psnr = 20 * np.log10(max_val / np.sqrt(mse))
    return psnr


def compute_ssim(pred, target, window_size=11, data_range=1.0):
    """
    Compute Structural Similarity Index (simplified version).
    
    Args:
        pred: Predicted image (numpy, H, W, C)
        target: Target image (numpy, H, W, C)
        window_size: Size of sliding window
        data_range: Range of the pixel values
    
    Returns:
        SSIM value
    """
    if isinstance(pred, torch.Tensor):
        pred = tensor_to_numpy(pred)
    if isinstance(target, torch.Tensor):
        target = tensor_to_numpy(target)
    
    # Constants for SSIM
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    
    # Mean
    mu_pred = cv2.blur(pred, (window_size, window_size))
    mu_target = cv2.blur(target, (window_size, window_size))
    
    # Variance
    sigma_pred_sq = cv2.blur(pred ** 2, (window_size, window_size)) - mu_pred ** 2
    sigma_target_sq = cv2.blur(target ** 2, (window_size, window_size)) - mu_target ** 2
    sigma_pred_target = cv2.blur(pred * target, (window_size, window_size)) - mu_pred * mu_target
    
    # SSIM
    numerator = (2 * mu_pred * mu_target + C1) * (2 * sigma_pred_target + C2)
    denominator = (mu_pred ** 2 + mu_target ** 2 + C1) * (sigma_pred_sq + sigma_target_sq + C2)
    
    ssim_map = numerator / denominator
    return np.mean(ssim_map)


def compute_l1_loss(pred, target):
    """Compute L1 (Mean Absolute Error) loss."""
    if isinstance(pred, torch.Tensor):
        return torch.mean(torch.abs(pred - target)).item()
    return np.mean(np.abs(pred - target))


def compute_l2_loss(pred, target):
    """Compute L2 (Mean Squared Error) loss."""
    if isinstance(pred, torch.Tensor):
        return torch.mean((pred - target) ** 2).item()
    return np.mean((pred - target) ** 2)


def visualize_results(input_img, output_img, target_img=None, save_path=None):
    """
    Visualize input, output, and optionally target images.
    
    Args:
        input_img: Input image (numpy or tensor)
        output_img: Output image (numpy or tensor)
        target_img: Optional target image
        save_path: Optional path to save visualization
    """
    # Convert to numpy if needed
    if isinstance(input_img, torch.Tensor):
        input_img = tensor_to_numpy(input_img)
    if isinstance(output_img, torch.Tensor):
        output_img = tensor_to_numpy(output_img)
    if target_img is not None and isinstance(target_img, torch.Tensor):
        target_img = tensor_to_numpy(target_img)
    
    # Clip values
    input_img = np.clip(input_img, 0, 1)
    output_img = np.clip(output_img, 0, 1)
    
    n_cols = 3 if target_img is not None else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
    
    axes[0].imshow(input_img)
    axes[0].set_title('Input')
    axes[0].axis('off')
    
    axes[1].imshow(output_img)
    axes[1].set_title('Output')
    axes[1].axis('off')
    
    if target_img is not None:
        target_img = np.clip(target_img, 0, 1)
        axes[2].imshow(target_img)
        axes[2].set_title('Target')
        axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_bilateral_grid(grid, depth_slice=None, save_path=None):
    """
    Visualize bilateral grid slices.
    
    Args:
        grid: Bilateral grid tensor (B, 12, D, H, W)
        depth_slice: Specific depth to visualize (None = all)
        save_path: Optional path to save visualization
    """
    if isinstance(grid, torch.Tensor):
        grid = grid[0].detach().cpu().numpy()  # Take first batch item
    
    n_coeffs, depth, h, w = grid.shape
    
    if depth_slice is not None:
        depths = [depth_slice]
    else:
        depths = list(range(depth))
    
    # Visualize RGB coefficients for identity transformation (diagonal elements)
    fig, axes = plt.subplots(len(depths), 3, figsize=(12, 4 * len(depths)))
    
    if len(depths) == 1:
        axes = axes.reshape(1, -1)
    
    for i, d in enumerate(depths):
        # R channel coefficient (r_r)
        axes[i, 0].imshow(grid[0, d], cmap='RdBu', vmin=-2, vmax=2)
        axes[i, 0].set_title(f'R coefficient (d={d})')
        axes[i, 0].axis('off')
        
        # G channel coefficient (g_g)
        axes[i, 1].imshow(grid[5, d], cmap='RdBu', vmin=-2, vmax=2)
        axes[i, 1].set_title(f'G coefficient (d={d})')
        axes[i, 1].axis('off')
        
        # B channel coefficient (b_b)
        axes[i, 2].imshow(grid[10, d], cmap='RdBu', vmin=-2, vmax=2)
        axes[i, 2].set_title(f'B coefficient (d={d})')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_guide(guide, save_path=None):
    """
    Visualize guidance map.
    
    Args:
        guide: Guidance map tensor (B, 1, H, W)
        save_path: Optional path to save visualization
    """
    if isinstance(guide, torch.Tensor):
        guide = guide[0, 0].detach().cpu().numpy()  # Take first batch item
    
    plt.figure(figsize=(8, 8))
    plt.imshow(guide, cmap='gray', vmin=0, vmax=1)
    plt.colorbar(label='Intensity')
    plt.title('Guidance Map')
    plt.axis('off')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


class AverageMeter:
    """Computes and stores the average and current value."""
    
    def __init__(self, name='', fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
    
    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


def create_sample_data_structure(root_dir):
    """
    Create sample directory structure for HDRNet dataset.
    
    Args:
        root_dir: Root directory to create structure in
    """
    input_dir = os.path.join(root_dir, 'input')
    output_dir = os.path.join(root_dir, 'output')
    
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Created directory structure:")
    print(f"  {root_dir}/")
    print(f"    input/  <- Place input (original) images here")
    print(f"    output/ <- Place corresponding enhanced images here")
    print(f"\nImage pairs should have matching filenames.")


def create_dummy_pair(root_dir, name='sample', size=(512, 512)):
    """
    Create a dummy image pair for testing.
    
    Args:
        root_dir: Root directory with input/output folders
        name: Base name for the images
        size: Image size (H, W)
    """
    # Create gradient input
    h, w = size
    x = np.linspace(0, 1, w)
    y = np.linspace(0, 1, h)
    xx, yy = np.meshgrid(x, y)
    
    input_img = np.stack([xx, yy, (xx + yy) / 2], axis=-1)
    input_img = (input_img * 255).astype(np.uint8)
    
    # Create "enhanced" output (boosted contrast)
    output_img = np.clip(input_img.astype(np.float32) * 1.2 + 10, 0, 255).astype(np.uint8)
    
    # Save
    input_path = os.path.join(root_dir, 'input', f'{name}.png')
    output_path = os.path.join(root_dir, 'output', f'{name}.png')
    
    cv2.imwrite(input_path, cv2.cvtColor(input_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(output_path, cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR))
    
    print(f"Created dummy pair: {input_path}, {output_path}")
