#!/usr/bin/env python3
"""
HDRNet Inference Script
Apply trained HDRNet model to enhance images.
"""

import os
import argparse
import time
import glob

import cv2
import numpy as np
import torch
from tqdm import tqdm

from hdrnet import HDRNet, create_hdrnet
from hdrnet.utils import (
    load_image, 
    save_image, 
    numpy_to_tensor, 
    tensor_to_numpy,
    visualize_results,
    visualize_guide,
    visualize_bilateral_grid
)


def parse_args():
    parser = argparse.ArgumentParser(description='HDRNet Inference')
    
    # Input/output arguments
    parser.add_argument('--input', type=str, required=True,
                        help='Input image or directory')
    parser.add_argument('--output', type=str, required=True,
                        help='Output image or directory')
    
    # Model arguments
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--low_res_size', type=int, default=256,
                        help='Low resolution input size')
    parser.add_argument('--base_features', type=int, default=8,
                        help='Base number of features (must match training)')
    parser.add_argument('--grid_depth', type=int, default=8,
                        help='Depth of bilateral grid (must match training)')
    
    # Processing arguments
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for processing')
    
    # Visualization arguments
    parser.add_argument('--visualize', action='store_true',
                        help='Save visualization of results')
    parser.add_argument('--show_guide', action='store_true',
                        help='Visualize guidance map')
    parser.add_argument('--show_grid', action='store_true',
                        help='Visualize bilateral grid')
    
    return parser.parse_args()


def load_model(checkpoint_path, config, device):
    """Load trained model from checkpoint."""
    model = create_hdrnet(config)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    print(f"Loaded model from {checkpoint_path}")
    return model


def process_single_image(model, image_path, output_path, config, device, args):
    """Process a single image."""
    # Load image
    img = load_image(image_path)
    original_size = img.shape[:2]
    
    # Convert to tensor
    input_tensor = numpy_to_tensor(img, device)
    
    # Create low resolution version
    low_res = cv2.resize(img, (config['low_res_size'], config['low_res_size']), 
                         interpolation=cv2.INTER_LINEAR)
    low_res_tensor = numpy_to_tensor(low_res, device)
    
    # Run inference
    with torch.no_grad():
        start_time = time.time()
        output = model(input_tensor, low_res_tensor)
        inference_time = time.time() - start_time
    
    # Convert output to numpy
    output_np = tensor_to_numpy(output[0])
    output_np = np.clip(output_np, 0, 1)
    
    # Save output
    save_image(output_np, output_path)
    
    # Visualizations
    if args.visualize:
        vis_path = output_path.replace('.', '_comparison.')
        visualize_results(img, output_np, save_path=vis_path)
    
    if args.show_guide:
        guide = model.get_guide(input_tensor)
        guide_path = output_path.replace('.', '_guide.')
        visualize_guide(guide, save_path=guide_path)
    
    if args.show_grid:
        grid = model.get_grid(input_tensor, low_res_tensor)
        grid_path = output_path.replace('.', '_grid.')
        visualize_bilateral_grid(grid, save_path=grid_path)
    
    return inference_time, original_size


def process_directory(model, input_dir, output_dir, config, device, args):
    """Process all images in a directory."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all images
    extensions = ['jpg', 'jpeg', 'png', 'bmp', 'tiff']
    image_files = []
    for ext in extensions:
        image_files.extend(glob.glob(os.path.join(input_dir, f'*.{ext}')))
        image_files.extend(glob.glob(os.path.join(input_dir, f'*.{ext.upper()}')))
    
    if len(image_files) == 0:
        print(f"No images found in {input_dir}")
        return
    
    print(f"Processing {len(image_files)} images...")
    
    total_time = 0
    total_pixels = 0
    
    for image_path in tqdm(image_files):
        basename = os.path.basename(image_path)
        output_path = os.path.join(output_dir, basename)
        
        try:
            time_taken, size = process_single_image(
                model, image_path, output_path, config, device, args
            )
            total_time += time_taken
            total_pixels += size[0] * size[1]
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
    
    # Print statistics
    avg_time = total_time / len(image_files)
    avg_mpix = total_pixels / len(image_files) / 1e6
    
    print(f"\nProcessing complete!")
    print(f"  Average time per image: {avg_time*1000:.1f}ms")
    print(f"  Average megapixels: {avg_mpix:.2f}MP")
    print(f"  Average speed: {avg_mpix/avg_time:.1f}MP/s")


def main():
    args = parse_args()
    
    # Set device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = torch.device('cpu')
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Model configuration
    config = {
        'low_res_size': args.low_res_size,
        'base_features': args.base_features,
        'grid_depth': args.grid_depth,
        'use_guide_nn': True
    }
    
    # Load model
    model = load_model(args.checkpoint, config, device)
    
    # Process input
    if os.path.isfile(args.input):
        # Single image
        os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
        time_taken, size = process_single_image(
            model, args.input, args.output, config, device, args
        )
        print(f"Processed {args.input} -> {args.output}")
        print(f"  Resolution: {size[1]}x{size[0]}")
        print(f"  Time: {time_taken*1000:.1f}ms")
    
    elif os.path.isdir(args.input):
        # Directory of images
        process_directory(model, args.input, args.output, config, device, args)
    
    else:
        raise ValueError(f"Input not found: {args.input}")


if __name__ == '__main__':
    main()


# ============================================================================
# Interactive processing functions (for notebooks/scripts)
# ============================================================================

def enhance_image(image, model=None, checkpoint_path=None, device='cuda'):
    """
    Enhance a single image using HDRNet.
    
    Args:
        image: numpy array (H, W, 3) in RGB format, [0, 1] or [0, 255]
            OR path to image file
        model: Pre-loaded HDRNet model (optional)
        checkpoint_path: Path to checkpoint (required if model not provided)
        device: Device to use
    
    Returns:
        Enhanced image as numpy array (H, W, 3) in [0, 1]
    """
    # Load image if path provided
    if isinstance(image, str):
        image = load_image(image)
    
    # Normalize to [0, 1] if needed
    if image.max() > 1:
        image = image.astype(np.float32) / 255.0
    
    # Load model if not provided
    if model is None:
        if checkpoint_path is None:
            raise ValueError("Either model or checkpoint_path must be provided")
        
        config = {
            'low_res_size': 256,
            'base_features': 8,
            'grid_depth': 8,
            'use_guide_nn': True
        }
        model = load_model(checkpoint_path, config, torch.device(device))
    
    device = next(model.parameters()).device
    
    # Convert to tensor
    input_tensor = numpy_to_tensor(image, device)
    
    # Create low resolution version
    low_res = cv2.resize(image, (256, 256), interpolation=cv2.INTER_LINEAR)
    low_res_tensor = numpy_to_tensor(low_res, device)
    
    # Run inference
    with torch.no_grad():
        output = model(input_tensor, low_res_tensor)
    
    # Convert to numpy
    output_np = tensor_to_numpy(output[0])
    output_np = np.clip(output_np, 0, 1)
    
    return output_np


def create_enhancer(checkpoint_path, device='cuda'):
    """
    Create a reusable image enhancer function.
    
    Args:
        checkpoint_path: Path to model checkpoint
        device: Device to use
    
    Returns:
        Function that takes an image and returns enhanced version
    """
    config = {
        'low_res_size': 256,
        'base_features': 8,
        'grid_depth': 8,
        'use_guide_nn': True
    }
    model = load_model(checkpoint_path, config, torch.device(device))
    
    def enhancer(image):
        return enhance_image(image, model=model)
    
    return enhancer
