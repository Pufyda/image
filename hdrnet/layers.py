"""
HDRNet Custom Layers
Implementation of bilateral grid operations and slicing for Deep Bilateral Learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class BilateralSlice(nn.Module):
    """
    Bilateral Slicing operation.
    Slices a bilateral grid using a guidance map to produce affine coefficients.
    """
    
    def __init__(self):
        super(BilateralSlice, self).__init__()
    
    def forward(self, grid, guide):
        """
        Args:
            grid: (B, C, D, H, W) - bilateral grid with affine coefficients
            guide: (B, 1, H_full, W_full) - guidance map (normalized to [0, 1])
        
        Returns:
            output: (B, C, H_full, W_full) - sliced affine coefficients
        """
        device = grid.device
        batch_size, coeffs, grid_d, grid_h, grid_w = grid.shape
        _, _, full_h, full_w = guide.shape
        
        # Create coordinate grids
        # X and Y coordinates normalized to [-1, 1] for grid_sample
        xx = torch.linspace(-1, 1, full_w, device=device)
        yy = torch.linspace(-1, 1, full_h, device=device)
        
        # Z coordinate from guide, scaled to [-1, 1]
        guide_scaled = guide * 2 - 1  # (B, 1, H_full, W_full)
        
        # Create meshgrid
        grid_y, grid_x = torch.meshgrid(yy, xx, indexing='ij')
        grid_x = grid_x.unsqueeze(0).unsqueeze(-1).expand(batch_size, full_h, full_w, 1)
        grid_y = grid_y.unsqueeze(0).unsqueeze(-1).expand(batch_size, full_h, full_w, 1)
        grid_z = guide_scaled.permute(0, 2, 3, 1)  # (B, H_full, W_full, 1)
        
        # Sampling grid: (B, H_full, W_full, 3) -> (x, y, z)
        sample_grid = torch.cat([grid_x, grid_y, grid_z], dim=-1)
        
        # grid_sample expects (B, C, D, H, W) and grid (B, D_out, H_out, W_out, 3)
        # We want to sample at each (x, y) position with depth z from guide
        # Reshape for 3D sampling
        sample_grid = sample_grid.unsqueeze(1)  # (B, 1, H_full, W_full, 3)
        
        # Sample from the bilateral grid
        output = F.grid_sample(
            grid, 
            sample_grid, 
            mode='bilinear', 
            padding_mode='border', 
            align_corners=True
        )
        
        # Output shape: (B, C, 1, H_full, W_full)
        output = output.squeeze(2)  # (B, C, H_full, W_full)
        
        return output


class BilateralSliceApply(nn.Module):
    """
    Applies sliced affine transformation to the input image.
    """
    
    def __init__(self):
        super(BilateralSliceApply, self).__init__()
        self.slice = BilateralSlice()
    
    def forward(self, grid, guide, input_image):
        """
        Args:
            grid: (B, 12, D, H, W) - bilateral grid (3 output channels x 4 coeffs each)
            guide: (B, 1, H_full, W_full) - guidance map
            input_image: (B, 3, H_full, W_full) - input RGB image
        
        Returns:
            output: (B, 3, H_full, W_full) - transformed image
        """
        # Slice the grid using the guide
        coeffs = self.slice(grid, guide)  # (B, 12, H_full, W_full)
        
        # Apply affine transformation per pixel
        # coeffs layout: [r_r, r_g, r_b, r_o, g_r, g_g, g_b, g_o, b_r, b_g, b_b, b_o]
        # For each output channel: out_c = sum(coeff_c_i * in_i) + offset_c
        
        batch_size = input_image.shape[0]
        
        # Reshape coefficients for matrix multiplication
        # (B, 12, H, W) -> (B, 3, 4, H, W)
        coeffs = coeffs.view(batch_size, 3, 4, coeffs.shape[2], coeffs.shape[3])
        
        # Split into weights and biases
        weights = coeffs[:, :, :3, :, :]  # (B, 3, 3, H, W)
        biases = coeffs[:, :, 3:, :, :]   # (B, 3, 1, H, W)
        
        # Apply transformation: out = weights @ input + biases
        # input_image: (B, 3, H, W) -> (B, 3, 1, H, W)
        input_expanded = input_image.unsqueeze(2)
        
        # Perform element-wise multiplication and sum
        output = torch.sum(weights * input_expanded, dim=2) + biases.squeeze(2)
        
        return output


class ConvBlock(nn.Module):
    """
    Convolution block with optional batch normalization and activation.
    """
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, 
                 padding=1, use_bn=True, activation='relu'):
        super(ConvBlock, self).__init__()
        
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=not use_bn)
        ]
        
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
        
        if activation == 'relu':
            layers.append(nn.ReLU(inplace=True))
        elif activation == 'leaky_relu':
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        elif activation == 'none':
            pass
        
        self.block = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.block(x)


class FC(nn.Module):
    """
    Fully connected layer with optional batch normalization and activation.
    Using LayerNorm instead of BatchNorm1d to avoid issues with batch_size=1.
    """
    
    def __init__(self, in_features, out_features, use_bn=True, activation='relu'):
        super(FC, self).__init__()
        
        layers = [nn.Linear(in_features, out_features, bias=not use_bn)]
        
        if use_bn:
            # Use LayerNorm instead of BatchNorm1d to handle batch_size=1
            layers.append(nn.LayerNorm(out_features))
        
        if activation == 'relu':
            layers.append(nn.ReLU(inplace=True))
        elif activation == 'leaky_relu':
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        elif activation == 'none':
            pass
        
        self.block = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.block(x)


class GuideNN(nn.Module):
    """
    Guide Network - learns the guidance map from full resolution input.
    A lightweight network that produces a per-pixel intensity value.
    """
    
    def __init__(self, in_channels=3, num_features=16):
        super(GuideNN, self).__init__()
        
        self.conv1 = ConvBlock(in_channels, num_features, kernel_size=1, padding=0, use_bn=False)
        self.conv2 = nn.Conv2d(num_features, 1, kernel_size=1, padding=0)
        
        # Initialize with identity-like mapping (grayscale)
        self._initialize_weights()
    
    def _initialize_weights(self):
        # Initialize first conv to approximate luminance
        with torch.no_grad():
            self.conv1.block[0].weight.data.normal_(0, 0.01)
            self.conv1.block[0].bias.data.zero_()
    
    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) - full resolution input image
        
        Returns:
            guide: (B, 1, H, W) - guidance map in [0, 1]
        """
        x = self.conv1(x)
        x = self.conv2(x)
        x = torch.sigmoid(x)
        return x


class PointwiseNN(nn.Module):
    """
    Pointwise neural network for computing guidance.
    More expressive than simple GuideNN.
    """
    
    def __init__(self, in_channels=3, num_features=16, num_layers=3):
        super(PointwiseNN, self).__init__()
        
        layers = []
        
        # First layer
        layers.append(ConvBlock(in_channels, num_features, kernel_size=1, padding=0, use_bn=False))
        
        # Middle layers
        for _ in range(num_layers - 2):
            layers.append(ConvBlock(num_features, num_features, kernel_size=1, padding=0, use_bn=False))
        
        # Last layer
        layers.append(nn.Conv2d(num_features, 1, kernel_size=1, padding=0))
        layers.append(nn.Sigmoid())
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)
