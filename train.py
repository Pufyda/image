#!/usr/bin/env python3
"""
HDRNet Training Script
Train HDRNet for image enhancement using paired input/output images.
"""

import os
import argparse
import time
import json
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from hdrnet import HDRNet, create_hdrnet
from hdrnet.dataset import create_dataloader
from hdrnet.utils import (
    AverageMeter, 
    compute_psnr, 
    compute_ssim,
    tensor_to_numpy,
    visualize_results
)


def parse_args():
    parser = argparse.ArgumentParser(description='Train HDRNet')
    
    # Data arguments
    parser.add_argument('--data_root', type=str, required=True,
                        help='Root directory containing input/output folders')
    parser.add_argument('--val_root', type=str, default=None,
                        help='Validation data root (optional)')
    parser.add_argument('--input_dir', type=str, default='input',
                        help='Name of input images directory')
    parser.add_argument('--output_dir', type=str, default='output',
                        help='Name of output images directory')
    
    # Model arguments
    parser.add_argument('--low_res_size', type=int, default=256,
                        help='Low resolution input size')
    parser.add_argument('--full_res_size', type=int, default=512,
                        help='Full resolution crop size for training')
    parser.add_argument('--base_features', type=int, default=8,
                        help='Base number of features in the model')
    parser.add_argument('--grid_depth', type=int, default=8,
                        help='Depth of bilateral grid')
    parser.add_argument('--use_guide_nn', action='store_true', default=True,
                        help='Use learned guide network')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    
    # Loss arguments
    parser.add_argument('--l1_weight', type=float, default=1.0,
                        help='Weight for L1 loss')
    parser.add_argument('--l2_weight', type=float, default=0.0,
                        help='Weight for L2 loss')
    parser.add_argument('--perceptual_weight', type=float, default=0.0,
                        help='Weight for perceptual loss (requires VGG)')
    
    # Checkpoint arguments
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--save_every', type=int, default=5,
                        help='Save checkpoint every N epochs')
    
    # Logging arguments
    parser.add_argument('--log_dir', type=str, default='logs',
                        help='TensorBoard log directory')
    parser.add_argument('--log_every', type=int, default=100,
                        help='Log every N iterations')
    
    # Other arguments
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    return parser.parse_args()


class CombinedLoss(nn.Module):
    """Combined loss function for HDRNet training."""
    
    def __init__(self, l1_weight=1.0, l2_weight=0.0, perceptual_weight=0.0):
        super(CombinedLoss, self).__init__()
        
        self.l1_weight = l1_weight
        self.l2_weight = l2_weight
        self.perceptual_weight = perceptual_weight
        
        self.l1_loss = nn.L1Loss()
        self.l2_loss = nn.MSELoss()
        
        # Optional: Add perceptual loss with VGG
        self.vgg = None
        if perceptual_weight > 0:
            self._init_vgg()
    
    def _init_vgg(self):
        """Initialize VGG for perceptual loss."""
        try:
            from torchvision.models import vgg16, VGG16_Weights
            vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16]
            vgg.eval()
            for param in vgg.parameters():
                param.requires_grad = False
            self.vgg = vgg
            print("Initialized VGG for perceptual loss")
        except Exception as e:
            print(f"Warning: Could not initialize VGG for perceptual loss: {e}")
            self.perceptual_weight = 0
    
    def forward(self, pred, target):
        """
        Compute combined loss.
        
        Args:
            pred: Predicted image (B, 3, H, W)
            target: Target image (B, 3, H, W)
        
        Returns:
            total_loss: Combined loss value
            loss_dict: Dictionary of individual losses
        """
        losses = {}
        total_loss = 0
        
        # L1 loss
        if self.l1_weight > 0:
            l1 = self.l1_loss(pred, target)
            losses['l1'] = l1.item()
            total_loss += self.l1_weight * l1
        
        # L2 loss
        if self.l2_weight > 0:
            l2 = self.l2_loss(pred, target)
            losses['l2'] = l2.item()
            total_loss += self.l2_weight * l2
        
        # Perceptual loss
        if self.perceptual_weight > 0 and self.vgg is not None:
            # Normalize to ImageNet stats
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(pred.device)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(pred.device)
            
            pred_norm = (pred - mean) / std
            target_norm = (target - mean) / std
            
            pred_features = self.vgg(pred_norm)
            target_features = self.vgg(target_norm)
            
            perceptual = self.l2_loss(pred_features, target_features)
            losses['perceptual'] = perceptual.item()
            total_loss += self.perceptual_weight * perceptual
        
        losses['total'] = total_loss.item()
        
        return total_loss, losses


def train_one_epoch(model, dataloader, optimizer, criterion, device, epoch, args, writer):
    """Train for one epoch."""
    model.train()
    
    loss_meter = AverageMeter('Loss')
    psnr_meter = AverageMeter('PSNR')
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    
    for i, batch in enumerate(pbar):
        input_full = batch['input'].to(device)
        input_low = batch['input_low'].to(device)
        target = batch['target'].to(device)
        
        # Forward pass
        output = model(input_full, input_low)
        
        # Compute loss
        loss, loss_dict = criterion(output, target)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Compute metrics
        with torch.no_grad():
            psnr = compute_psnr(output, target)
        
        # Update meters
        loss_meter.update(loss_dict['total'], input_full.size(0))
        psnr_meter.update(psnr, input_full.size(0))
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'psnr': f'{psnr_meter.avg:.2f}'
        })
        
        # Log to TensorBoard
        global_step = epoch * len(dataloader) + i
        if i % args.log_every == 0 and writer is not None:
            writer.add_scalar('Train/Loss', loss_dict['total'], global_step)
            writer.add_scalar('Train/PSNR', psnr, global_step)
            
            for loss_name, loss_val in loss_dict.items():
                if loss_name != 'total':
                    writer.add_scalar(f'Train/{loss_name}', loss_val, global_step)
    
    return loss_meter.avg, psnr_meter.avg


@torch.no_grad()
def validate(model, dataloader, criterion, device, epoch, writer):
    """Validate the model."""
    model.eval()
    
    loss_meter = AverageMeter('Loss')
    psnr_meter = AverageMeter('PSNR')
    ssim_meter = AverageMeter('SSIM')
    
    for batch in tqdm(dataloader, desc='Validation'):
        input_full = batch['input'].to(device)
        input_low = batch['input_low'].to(device)
        target = batch['target'].to(device)
        
        # Forward pass
        output = model(input_full, input_low)
        
        # Compute loss
        loss, loss_dict = criterion(output, target)
        
        # Compute metrics
        psnr = compute_psnr(output, target)
        ssim = compute_ssim(
            tensor_to_numpy(output[0]), 
            tensor_to_numpy(target[0])
        )
        
        loss_meter.update(loss_dict['total'], input_full.size(0))
        psnr_meter.update(psnr, input_full.size(0))
        ssim_meter.update(ssim, input_full.size(0))
    
    # Log to TensorBoard
    if writer is not None:
        writer.add_scalar('Val/Loss', loss_meter.avg, epoch)
        writer.add_scalar('Val/PSNR', psnr_meter.avg, epoch)
        writer.add_scalar('Val/SSIM', ssim_meter.avg, epoch)
        
        # Log sample images
        writer.add_images('Val/Input', input_full[:4], epoch)
        writer.add_images('Val/Output', output[:4], epoch)
        writer.add_images('Val/Target', target[:4], epoch)
    
    return loss_meter.avg, psnr_meter.avg, ssim_meter.avg


def save_checkpoint(model, optimizer, epoch, best_psnr, path):
    """Save training checkpoint."""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_psnr': best_psnr
    }, path)
    print(f"Saved checkpoint to {path}")


def load_checkpoint(model, optimizer, path, device):
    """Load training checkpoint."""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    best_psnr = checkpoint.get('best_psnr', 0)
    print(f"Loaded checkpoint from {path} (epoch {epoch})")
    return epoch, best_psnr


def main():
    args = parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Set device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = torch.device('cpu')
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Create directories
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # Create model
    model_config = {
        'low_res_size': args.low_res_size,
        'base_features': args.base_features,
        'grid_depth': args.grid_depth,
        'use_guide_nn': args.use_guide_nn
    }
    model = create_hdrnet(model_config)
    model = model.to(device)
    
    # Print model info
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    
    # Create optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Create learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=args.epochs,
        eta_min=args.lr * 0.01
    )
    
    # Create loss function
    criterion = CombinedLoss(
        l1_weight=args.l1_weight,
        l2_weight=args.l2_weight,
        perceptual_weight=args.perceptual_weight
    )
    if criterion.vgg is not None:
        criterion.vgg = criterion.vgg.to(device)
    
    # Create dataloaders
    train_loader = create_dataloader(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        low_res_size=args.low_res_size,
        full_res_size=args.full_res_size,
        augment=True,
        shuffle=True,
        input_dir=args.input_dir,
        output_dir=args.output_dir
    )
    
    val_loader = None
    if args.val_root is not None:
        val_loader = create_dataloader(
            data_root=args.val_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            low_res_size=args.low_res_size,
            full_res_size=args.full_res_size,
            augment=False,
            shuffle=False,
            input_dir=args.input_dir,
            output_dir=args.output_dir
        )
    
    # Create TensorBoard writer
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    writer = SummaryWriter(os.path.join(args.log_dir, f'hdrnet_{timestamp}'))
    
    # Resume from checkpoint if specified
    start_epoch = 0
    best_psnr = 0
    if args.resume is not None:
        start_epoch, best_psnr = load_checkpoint(model, optimizer, args.resume, device)
        start_epoch += 1
    
    # Save training config
    config_path = os.path.join(args.checkpoint_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    # Training loop
    print(f"\nStarting training from epoch {start_epoch}")
    print(f"Training samples: {len(train_loader.dataset)}")
    if val_loader:
        print(f"Validation samples: {len(val_loader.dataset)}")
    
    for epoch in range(start_epoch, args.epochs):
        # Train
        train_loss, train_psnr = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch, args, writer
        )
        
        # Update learning rate
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        writer.add_scalar('Train/LR', current_lr, epoch)
        
        print(f"Epoch {epoch}: Train Loss={train_loss:.4f}, PSNR={train_psnr:.2f}, LR={current_lr:.6f}")
        
        # Validate
        if val_loader is not None:
            val_loss, val_psnr, val_ssim = validate(
                model, val_loader, criterion, device, epoch, writer
            )
            print(f"         Val Loss={val_loss:.4f}, PSNR={val_psnr:.2f}, SSIM={val_ssim:.4f}")
            
            # Save best model
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                save_checkpoint(
                    model, optimizer, epoch, best_psnr,
                    os.path.join(args.checkpoint_dir, 'best_model.pth')
                )
        
        # Save periodic checkpoint
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(
                model, optimizer, epoch, best_psnr,
                os.path.join(args.checkpoint_dir, f'checkpoint_epoch{epoch}.pth')
            )
    
    # Save final model
    save_checkpoint(
        model, optimizer, args.epochs - 1, best_psnr,
        os.path.join(args.checkpoint_dir, 'final_model.pth')
    )
    
    writer.close()
    print(f"\nTraining complete! Best PSNR: {best_psnr:.2f}")


if __name__ == '__main__':
    main()
