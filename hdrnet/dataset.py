"""
HDRNet Dataset and DataLoader
Handles paired input/output images for training HDRNet.
"""

import os
import glob
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image


class HDRNetDataset(Dataset):
    """
    Dataset for HDRNet training with paired input/output images.
    
    Expects directory structure:
        data_root/
            input/
                image1.jpg
                image2.jpg
                ...
            output/
                image1.jpg  (corresponding enhanced version)
                image2.jpg
                ...
    """
    
    def __init__(self, 
                 data_root,
                 input_dir='input',
                 output_dir='output',
                 low_res_size=256,
                 full_res_size=None,
                 augment=True,
                 extensions=('jpg', 'jpeg', 'png', 'bmp', 'tiff')):
        """
        Args:
            data_root: Root directory containing input and output folders
            input_dir: Name of input images directory
            output_dir: Name of output (target) images directory
            low_res_size: Size for low resolution stream
            full_res_size: Size for full resolution (None = keep original)
            augment: Whether to apply data augmentation
            extensions: Valid image file extensions
        """
        super(HDRNetDataset, self).__init__()
        
        self.data_root = data_root
        self.input_path = os.path.join(data_root, input_dir)
        self.output_path = os.path.join(data_root, output_dir)
        self.low_res_size = low_res_size
        self.full_res_size = full_res_size
        self.augment = augment
        
        # Find all image pairs
        self.image_pairs = self._find_image_pairs(extensions)
        
        if len(self.image_pairs) == 0:
            raise ValueError(f"No image pairs found in {data_root}")
        
        print(f"Found {len(self.image_pairs)} image pairs")
    
    def _find_image_pairs(self, extensions):
        """Find matching input/output image pairs."""
        pairs = []
        
        # Get all input images
        input_files = []
        for ext in extensions:
            input_files.extend(glob.glob(os.path.join(self.input_path, f'*.{ext}')))
            input_files.extend(glob.glob(os.path.join(self.input_path, f'*.{ext.upper()}')))
        
        for input_file in input_files:
            basename = os.path.basename(input_file)
            name, ext = os.path.splitext(basename)
            
            # Look for corresponding output file
            for out_ext in extensions:
                output_file = os.path.join(self.output_path, f'{name}.{out_ext}')
                if os.path.exists(output_file):
                    pairs.append((input_file, output_file))
                    break
                
                output_file = os.path.join(self.output_path, f'{name}.{out_ext.upper()}')
                if os.path.exists(output_file):
                    pairs.append((input_file, output_file))
                    break
        
        return pairs
    
    def __len__(self):
        return len(self.image_pairs)
    
    def _load_image_cv2(self, path):
        """Load image using OpenCV and convert to RGB float [0, 1]."""
        # Read image with OpenCV (BGR format)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        
        if img is None:
            raise ValueError(f"Could not load image: {path}")
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Convert to float [0, 1]
        img = img.astype(np.float32) / 255.0
        
        return img
    
    def _resize_image(self, img, size):
        """Resize image using OpenCV."""
        if size is None:
            return img
        
        if isinstance(size, int):
            size = (size, size)
        
        # cv2.resize expects (width, height)
        resized = cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
        return resized
    
    def _random_crop(self, img1, img2, crop_size):
        """Apply random crop to both images with same coordinates."""
        h, w = img1.shape[:2]
        
        if h < crop_size or w < crop_size:
            # If image is smaller than crop size, resize up first
            scale = max(crop_size / h, crop_size / w) * 1.1
            new_h, new_w = int(h * scale), int(w * scale)
            img1 = cv2.resize(img1, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            img2 = cv2.resize(img2, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            h, w = new_h, new_w
        
        # Random crop position
        top = random.randint(0, h - crop_size)
        left = random.randint(0, w - crop_size)
        
        img1 = img1[top:top+crop_size, left:left+crop_size]
        img2 = img2[top:top+crop_size, left:left+crop_size]
        
        return img1, img2
    
    def _augment_pair(self, input_img, output_img):
        """Apply data augmentation to both images."""
        # Random horizontal flip
        if random.random() > 0.5:
            input_img = np.fliplr(input_img).copy()
            output_img = np.fliplr(output_img).copy()
        
        # Random vertical flip
        if random.random() > 0.5:
            input_img = np.flipud(input_img).copy()
            output_img = np.flipud(output_img).copy()
        
        # Random 90-degree rotation
        k = random.randint(0, 3)
        if k > 0:
            input_img = np.rot90(input_img, k).copy()
            output_img = np.rot90(output_img, k).copy()
        
        return input_img, output_img
    
    def _to_tensor(self, img):
        """Convert numpy image (H, W, C) to tensor (C, H, W)."""
        tensor = torch.from_numpy(img.transpose(2, 0, 1))
        return tensor.float()
    
    def __getitem__(self, idx):
        """
        Returns:
            dict with keys:
                - 'input': Full resolution input tensor (C, H, W)
                - 'input_low': Low resolution input tensor (C, h, w)
                - 'target': Target output tensor (C, H, W)
        """
        input_path, output_path = self.image_pairs[idx]
        
        # Load images using OpenCV
        input_img = self._load_image_cv2(input_path)
        output_img = self._load_image_cv2(output_path)
        
        # Ensure same size
        if input_img.shape != output_img.shape:
            # Resize output to match input
            output_img = cv2.resize(output_img, 
                                    (input_img.shape[1], input_img.shape[0]),
                                    interpolation=cv2.INTER_LINEAR)
        
        # Apply augmentation
        if self.augment:
            input_img, output_img = self._augment_pair(input_img, output_img)
            
            # Random crop if full_res_size is specified
            if self.full_res_size is not None:
                input_img, output_img = self._random_crop(
                    input_img, output_img, self.full_res_size
                )
        else:
            # Resize if specified
            if self.full_res_size is not None:
                input_img = self._resize_image(input_img, self.full_res_size)
                output_img = self._resize_image(output_img, self.full_res_size)
        
        # Create low resolution version
        input_low = self._resize_image(input_img, self.low_res_size)
        
        # Convert to tensors
        input_tensor = self._to_tensor(input_img)
        input_low_tensor = self._to_tensor(input_low)
        output_tensor = self._to_tensor(output_img)
        
        return {
            'input': input_tensor,
            'input_low': input_low_tensor,
            'target': output_tensor,
            'input_path': input_path,
            'output_path': output_path
        }


class SingleImageDataset(Dataset):
    """
    Dataset for inference on single images (no pairs needed).
    """
    
    def __init__(self, 
                 image_dir,
                 low_res_size=256,
                 extensions=('jpg', 'jpeg', 'png', 'bmp', 'tiff')):
        """
        Args:
            image_dir: Directory containing images
            low_res_size: Size for low resolution stream
            extensions: Valid image file extensions
        """
        super(SingleImageDataset, self).__init__()
        
        self.image_dir = image_dir
        self.low_res_size = low_res_size
        
        # Find all images
        self.image_files = []
        for ext in extensions:
            self.image_files.extend(glob.glob(os.path.join(image_dir, f'*.{ext}')))
            self.image_files.extend(glob.glob(os.path.join(image_dir, f'*.{ext.upper()}')))
        
        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {image_dir}")
        
        print(f"Found {len(self.image_files)} images")
    
    def __len__(self):
        return len(self.image_files)
    
    def _load_image_cv2(self, path):
        """Load image using OpenCV and convert to RGB float [0, 1]."""
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not load image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        return img
    
    def _resize_image(self, img, size):
        """Resize image using OpenCV."""
        if isinstance(size, int):
            size = (size, size)
        resized = cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
        return resized
    
    def _to_tensor(self, img):
        """Convert numpy image (H, W, C) to tensor (C, H, W)."""
        tensor = torch.from_numpy(img.transpose(2, 0, 1))
        return tensor.float()
    
    def __getitem__(self, idx):
        """
        Returns:
            dict with keys:
                - 'input': Full resolution input tensor (C, H, W)
                - 'input_low': Low resolution input tensor (C, h, w)
                - 'path': Image file path
                - 'original_size': (H, W) original image size
        """
        image_path = self.image_files[idx]
        
        # Load image
        img = self._load_image_cv2(image_path)
        original_size = img.shape[:2]
        
        # Create low resolution version
        img_low = self._resize_image(img, self.low_res_size)
        
        # Convert to tensors
        input_tensor = self._to_tensor(img)
        input_low_tensor = self._to_tensor(img_low)
        
        return {
            'input': input_tensor,
            'input_low': input_low_tensor,
            'path': image_path,
            'original_size': original_size
        }


def create_dataloader(data_root,
                      batch_size=8,
                      num_workers=4,
                      low_res_size=256,
                      full_res_size=512,
                      augment=True,
                      shuffle=True,
                      input_dir='input',
                      output_dir='output'):
    """
    Create a DataLoader for HDRNet training.
    
    Args:
        data_root: Root directory containing input/output folders
        batch_size: Batch size for training
        num_workers: Number of data loading workers
        low_res_size: Size for low resolution stream
        full_res_size: Size for full resolution (for random crops during training)
        augment: Whether to apply data augmentation
        shuffle: Whether to shuffle data
        input_dir: Name of input images directory
        output_dir: Name of output images directory
    
    Returns:
        DataLoader instance
    """
    dataset = HDRNetDataset(
        data_root=data_root,
        input_dir=input_dir,
        output_dir=output_dir,
        low_res_size=low_res_size,
        full_res_size=full_res_size,
        augment=augment
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    return dataloader


def create_inference_dataloader(image_dir,
                                batch_size=1,
                                num_workers=2,
                                low_res_size=256):
    """
    Create a DataLoader for inference.
    
    Args:
        image_dir: Directory containing images to process
        batch_size: Batch size (usually 1 for inference)
        num_workers: Number of data loading workers
        low_res_size: Size for low resolution stream
    
    Returns:
        DataLoader instance
    """
    dataset = SingleImageDataset(
        image_dir=image_dir,
        low_res_size=low_res_size
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloader
