#!/usr/bin/env python3
"""
HDRNet Demo Script
Quick demo to test the HDRNet model without training.
"""

import os
import cv2
import numpy as np
import torch
from hdrnet import create_hdrnet
from hdrnet.utils import save_image, visualize_results, create_sample_data_structure


def create_test_image():
    """Create a test image with low contrast."""
    # Create a gradient image
    h, w = 512, 512
    x = np.linspace(0, 1, w)
    y = np.linspace(0, 1, h)
    xx, yy = np.meshgrid(x, y)
    
    # Create RGB channels with low contrast
    r = 0.3 + 0.4 * xx
    g = 0.2 + 0.4 * yy
    b = 0.25 + 0.3 * (xx + yy) / 2
    
    # Add some circles
    for _ in range(5):
        cx, cy = np.random.randint(100, 400, 2)
        radius = np.random.randint(30, 80)
        color = np.random.uniform(0.3, 0.7, 3)
        
        dist = np.sqrt((np.arange(w)[None, :] - cx)**2 + (np.arange(h)[:, None] - cy)**2)
        mask = dist < radius
        
        r[mask] = color[0]
        g[mask] = color[1]
        b[mask] = color[2]
    
    img = np.stack([r, g, b], axis=-1).astype(np.float32)
    return img


def main():
    print("=" * 60)
    print("HDRNet Demo - Deep Bilateral Learning")
    print("=" * 60)
    
    # Check device
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"✓ Using CUDA: {torch.cuda.get_device_name()}")
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        print("✓ Using Apple MPS (Metal Performance Shaders)")
    else:
        device = torch.device('cpu')
        print("✓ Using CPU")
    
    # Create model
    print("\n1. Creating HDRNet model...")
    model = create_hdrnet({
        'low_res_size': 256,
        'base_features': 8,
        'grid_depth': 8,
        'use_guide_nn': True
    })
    model = model.to(device)
    model.eval()
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"   Model parameters: {num_params:,}")
    
    # Create test image
    print("\n2. Creating test image...")
    test_img = create_test_image()
    print(f"   Image size: {test_img.shape[1]}x{test_img.shape[0]}")
    
    # Prepare inputs
    input_tensor = torch.from_numpy(test_img.transpose(2, 0, 1)).unsqueeze(0).to(device)
    
    low_res = cv2.resize(test_img, (256, 256), interpolation=cv2.INTER_LINEAR)
    low_res_tensor = torch.from_numpy(low_res.transpose(2, 0, 1)).unsqueeze(0).to(device)
    
    # Run inference
    print("\n3. Running HDRNet inference...")
    with torch.no_grad():
        # Warm up
        _ = model(input_tensor, low_res_tensor)
        
        # Timed run
        if device.type == 'cuda':
            torch.cuda.synchronize()
        
        import time
        start = time.time()
        output = model(input_tensor, low_res_tensor)
        
        if device.type == 'cuda':
            torch.cuda.synchronize()
        
        elapsed = time.time() - start
    
    print(f"   Inference time: {elapsed*1000:.1f}ms")
    
    # Convert output
    output_np = output[0].cpu().numpy().transpose(1, 2, 0)
    output_np = np.clip(output_np, 0, 1)
    
    # Get guide map for visualization
    with torch.no_grad():
        guide = model.get_guide(input_tensor)
    guide_np = guide[0, 0].cpu().numpy()
    
    # Save results
    print("\n4. Saving results...")
    os.makedirs('demo_output', exist_ok=True)
    
    # Save images
    save_image(test_img, 'demo_output/input.png')
    save_image(output_np, 'demo_output/output.png')
    
    # Save guide map
    guide_img = (guide_np * 255).astype(np.uint8)
    cv2.imwrite('demo_output/guide.png', guide_img)
    
    # Create comparison visualization
    visualize_results(test_img, output_np, save_path='demo_output/comparison.png')
    
    print("   ✓ demo_output/input.png")
    print("   ✓ demo_output/output.png")
    print("   ✓ demo_output/guide.png")
    print("   ✓ demo_output/comparison.png")
    
    # Test with a real image if available
    print("\n5. Looking for real images to test...")
    test_paths = [
        os.path.expanduser('~/Desktop'),
        os.path.expanduser('~/Pictures'),
        os.path.expanduser('~/Downloads'),
    ]
    
    real_image = None
    for path in test_paths:
        if os.path.exists(path):
            for ext in ['jpg', 'jpeg', 'png']:
                import glob
                images = glob.glob(os.path.join(path, f'*.{ext}'))
                if images:
                    real_image = images[0]
                    break
        if real_image:
            break
    
    if real_image:
        print(f"   Found: {real_image}")
        try:
            # Load real image
            img = cv2.imread(real_image)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype(np.float32) / 255.0
            
            # Resize if too large
            max_size = 1024
            h, w = img.shape[:2]
            if max(h, w) > max_size:
                scale = max_size / max(h, w)
                img = cv2.resize(img, (int(w*scale), int(h*scale)))
            
            # Process
            input_t = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)
            low_t = torch.from_numpy(
                cv2.resize(img, (256, 256)).transpose(2, 0, 1)
            ).unsqueeze(0).to(device)
            
            with torch.no_grad():
                out = model(input_t, low_t)
            
            out_np = out[0].cpu().numpy().transpose(1, 2, 0)
            out_np = np.clip(out_np, 0, 1)
            
            save_image(img, 'demo_output/real_input.png')
            save_image(out_np, 'demo_output/real_output.png')
            visualize_results(img, out_np, save_path='demo_output/real_comparison.png')
            
            print("   ✓ demo_output/real_input.png")
            print("   ✓ demo_output/real_output.png")
            print("   ✓ demo_output/real_comparison.png")
        except Exception as e:
            print(f"   Could not process real image: {e}")
    else:
        print("   No real images found (will use synthetic test only)")
    
    # Create sample data structure for training
    print("\n6. Creating sample data structure for training...")
    create_sample_data_structure('sample_data')
    
    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Check demo_output/ for results")
    print("  2. Place training data in sample_data/input and sample_data/output")
    print("  3. Train: python train.py --data_root sample_data --epochs 50")
    print("  4. Infer: python inference.py --input img.jpg --output out.jpg --checkpoint checkpoints/best_model.pth")


if __name__ == '__main__':
    main()
