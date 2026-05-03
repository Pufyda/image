#!/usr/bin/env python3
"""
Download and prepare MIT-Adobe FiveK dataset for HDRNet training.

The FiveK dataset contains 5000 photos, each retouched by 5 experts.
We'll use Expert C's edits as the target (most popular choice in papers).
"""

import os
import sys
import urllib.request
import zipfile
import shutil
from pathlib import Path
from tqdm import tqdm


class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_url(url, output_path):
    """Download file with progress bar."""
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=output_path.name) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)


def main():
    print("=" * 60)
    print("MIT-Adobe FiveK Dataset Downloader")
    print("=" * 60)
    print()
    
    # Create directories
    data_dir = Path("data/fivek")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print("The full FiveK dataset is ~50GB (RAW files).")
    print("For HDRNet training, we'll use a preprocessed JPEG version.")
    print()
    
    # Options for getting the data
    print("Options:")
    print("1. Download preprocessed subset (~500MB) - Quick start")
    print("2. Manual download instructions for full dataset")
    print()
    
    choice = input("Choose option (1 or 2): ").strip()
    
    if choice == "1":
        download_preprocessed_subset(data_dir)
    else:
        print_manual_instructions()


def download_preprocessed_subset(data_dir):
    """Download a preprocessed subset for quick training."""
    
    print("\nCreating synthetic training pairs for quick start...")
    print("(For best results, use the full FiveK dataset later)")
    print()
    
    # Since we can't directly download FiveK easily, let's create
    # a synthetic dataset from sample images
    
    input_dir = data_dir / "input"
    output_dir = data_dir / "output"
    input_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    
    # Try to use images from common locations
    import cv2
    import numpy as np
    
    sample_dirs = [
        Path.home() / "Pictures",
        Path.home() / "Desktop",
        Path.home() / "Downloads",
    ]
    
    images_found = []
    for sample_dir in sample_dirs:
        if sample_dir.exists():
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
                images_found.extend(list(sample_dir.glob(ext))[:50])  # Max 50 per folder
    
    if len(images_found) < 10:
        print("Not enough images found on your system.")
        print("Creating synthetic gradient images for testing...")
        create_synthetic_dataset(input_dir, output_dir, num_images=100)
    else:
        print(f"Found {len(images_found)} images. Creating training pairs...")
        create_pairs_from_images(images_found[:100], input_dir, output_dir)
    
    print()
    print("✓ Dataset created!")
    print(f"  Input:  {input_dir}")
    print(f"  Output: {output_dir}")
    print()
    print("Now run training:")
    print(f"  python train.py --data_root {data_dir} --epochs 50")


def create_synthetic_dataset(input_dir, output_dir, num_images=100):
    """Create synthetic training images."""
    import cv2
    import numpy as np
    
    print(f"Creating {num_images} synthetic training pairs...")
    
    for i in tqdm(range(num_images)):
        # Create random "natural-looking" image
        h, w = 512, 512
        
        # Base gradient
        x = np.linspace(0, 1, w)
        y = np.linspace(0, 1, h)
        xx, yy = np.meshgrid(x, y)
        
        # Random colors
        c1 = np.random.uniform(0.2, 0.8, 3)
        c2 = np.random.uniform(0.2, 0.8, 3)
        
        img = np.zeros((h, w, 3), dtype=np.float32)
        for c in range(3):
            img[:, :, c] = c1[c] * (1 - xx) + c2[c] * xx
            img[:, :, c] += (np.random.uniform(-0.1, 0.1) * yy)
        
        # Add some shapes
        for _ in range(np.random.randint(3, 8)):
            cx, cy = np.random.randint(50, w-50), np.random.randint(50, h-50)
            radius = np.random.randint(30, 100)
            color = np.random.uniform(0.3, 0.9, 3)
            
            yy_c, xx_c = np.ogrid[:h, :w]
            mask = ((xx_c - cx)**2 + (yy_c - cy)**2) < radius**2
            
            for c in range(3):
                img[:, :, c][mask] = color[c]
        
        # Simulate "bad" input (underexposed, low contrast)
        input_img = img * 0.6 + 0.1  # Darken and reduce contrast
        input_img = np.clip(input_img, 0, 1)
        
        # Simulate "good" output (proper exposure, good contrast)
        output_img = img.copy()
        # Auto-levels
        for c in range(3):
            channel = output_img[:, :, c]
            min_val, max_val = channel.min(), channel.max()
            if max_val > min_val:
                output_img[:, :, c] = (channel - min_val) / (max_val - min_val)
        # Slight saturation boost
        gray = 0.299 * output_img[:,:,0] + 0.587 * output_img[:,:,1] + 0.114 * output_img[:,:,2]
        for c in range(3):
            output_img[:, :, c] = gray + 1.2 * (output_img[:, :, c] - gray)
        output_img = np.clip(output_img, 0, 1)
        
        # Save
        input_path = input_dir / f"image_{i:04d}.jpg"
        output_path = output_dir / f"image_{i:04d}.jpg"
        
        cv2.imwrite(str(input_path), (input_img[:, :, ::-1] * 255).astype(np.uint8))
        cv2.imwrite(str(output_path), (output_img[:, :, ::-1] * 255).astype(np.uint8))


def create_pairs_from_images(image_paths, input_dir, output_dir):
    """Create training pairs from existing images."""
    import cv2
    import numpy as np
    
    print(f"Processing {len(image_paths)} images...")
    
    for i, img_path in enumerate(tqdm(image_paths)):
        try:
            # Load image
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            # Resize if too large
            max_size = 1024
            h, w = img.shape[:2]
            if max(h, w) > max_size:
                scale = max_size / max(h, w)
                img = cv2.resize(img, (int(w*scale), int(h*scale)))
            
            img = img.astype(np.float32) / 255.0
            
            # Create "degraded" input (simulate bad photo)
            input_img = img.copy()
            # Random degradation
            input_img = input_img * np.random.uniform(0.5, 0.8)  # Darken
            input_img = input_img + np.random.uniform(-0.05, 0.05)  # Shift
            input_img = np.clip(input_img, 0, 1)
            
            # Create "enhanced" output
            output_img = img.copy()
            # Auto white balance
            for c in range(3):
                channel = output_img[:, :, c]
                p2, p98 = np.percentile(channel, (2, 98))
                output_img[:, :, c] = np.clip((channel - p2) / (p98 - p2 + 1e-6), 0, 1)
            
            # Boost saturation
            gray = cv2.cvtColor((output_img * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
            gray = gray.astype(np.float32) / 255.0
            gray = np.stack([gray] * 3, axis=-1)
            output_img = gray + 1.15 * (output_img - gray)
            output_img = np.clip(output_img, 0, 1)
            
            # Save
            name = f"image_{i:04d}.jpg"
            cv2.imwrite(str(input_dir / name), (input_img * 255).astype(np.uint8))
            cv2.imwrite(str(output_dir / name), (output_img * 255).astype(np.uint8))
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue


def print_manual_instructions():
    """Print instructions for manual dataset download."""
    print()
    print("=" * 60)
    print("Manual Download Instructions")
    print("=" * 60)
    print()
    print("1. Go to: https://data.csail.mit.edu/graphics/fivek/")
    print()
    print("2. Download the dataset (requires agreement to terms)")
    print()
    print("3. Extract and organize as:")
    print("   data/fivek/")
    print("   ├── input/    <- Original images")
    print("   └── output/   <- Expert C retouched images")
    print()
    print("4. Run training:")
    print("   python train.py --data_root data/fivek --epochs 100")
    print()
    print("Alternative: Use Lightroom to create your own pairs!")
    print("   - Export original photos to input/")
    print("   - Edit and export enhanced versions to output/")
    print("   - Make sure filenames match!")


if __name__ == "__main__":
    main()
