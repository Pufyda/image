"""
HDRNet Model Architecture
Implementation of Deep Bilateral Learning for Real-Time Image Enhancement.

Paper: https://groups.csail.mit.edu/graphics/hdrnet/
Authors: Gharbi et al., SIGGRAPH 2017
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import ConvBlock, FC, BilateralSliceApply, GuideNN, PointwiseNN


class LowLevelFeatures(nn.Module):
    """
    Low-level feature extractor operating on downsampled input.
    Extracts local features that will be combined with global features.
    """
    
    def __init__(self, in_channels=3, num_features=8):
        super(LowLevelFeatures, self).__init__()
        
        # S-curve network for low-level features
        self.conv1 = ConvBlock(in_channels, num_features, kernel_size=3, stride=2, padding=1)
        self.conv2 = ConvBlock(num_features, num_features * 2, kernel_size=3, stride=2, padding=1)
        
    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) - low resolution input
        
        Returns:
            features: (B, 16, H/4, W/4) - local features
        """
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class SpatialFeatures(nn.Module):
    """
    Spatial feature extractor - processes low-res input to extract spatial features.
    Forms the base of the bilateral grid.
    """
    
    def __init__(self, in_channels=3, base_features=8):
        super(SpatialFeatures, self).__init__()
        
        # Splat: Low-level convolutional layers
        self.conv1 = ConvBlock(in_channels, base_features, kernel_size=3, stride=2, padding=1)
        self.conv2 = ConvBlock(base_features, base_features * 2, kernel_size=3, stride=2, padding=1)
        self.conv3 = ConvBlock(base_features * 2, base_features * 4, kernel_size=3, stride=2, padding=1)
        self.conv4 = ConvBlock(base_features * 4, base_features * 8, kernel_size=3, stride=2, padding=1)
        
    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) - low resolution input
        
        Returns:
            features: (B, 64, H/16, W/16) - spatial features
        """
        x = self.conv1(x)   # H/2
        x = self.conv2(x)   # H/4
        x = self.conv3(x)   # H/8
        x = self.conv4(x)   # H/16
        return x


class GlobalFeatures(nn.Module):
    """
    Global feature extractor - captures image-wide statistics.
    Uses both convolutions and fully connected layers.
    """
    
    def __init__(self, in_channels=64, num_features=64):
        super(GlobalFeatures, self).__init__()
        
        # Additional conv layers for global context
        self.conv1 = ConvBlock(in_channels, num_features, kernel_size=3, stride=2, padding=1)
        self.conv2 = ConvBlock(num_features, num_features, kernel_size=3, stride=2, padding=1)
        
        # Fully connected layers
        self.fc1 = FC(num_features * 4 * 4, 256)  # Assumes 64x64 low-res input -> 4x4 feature map
        self.fc2 = FC(256, 128)
        self.fc3 = FC(128, num_features, activation='none')  # Output without activation
        
    def forward(self, x):
        """
        Args:
            x: (B, 64, H/16, W/16) - spatial features (typically 4x4)
        
        Returns:
            global_features: (B, 64) - global feature vector
        """
        x = self.conv1(x)  # H/32
        x = self.conv2(x)  # H/64
        
        # Flatten and pass through FC layers
        x = x.view(x.shape[0], -1)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        
        return x


class LocalFeatures(nn.Module):
    """
    Local feature extractor - processes spatial features for local details.
    """
    
    def __init__(self, in_channels=64, num_features=64):
        super(LocalFeatures, self).__init__()
        
        self.conv1 = ConvBlock(in_channels, num_features, kernel_size=3, stride=1, padding=1)
        self.conv2 = ConvBlock(num_features, num_features, kernel_size=3, stride=1, padding=1, 
                               activation='none')
        
    def forward(self, x):
        """
        Args:
            x: (B, 64, H, W) - spatial features
        
        Returns:
            local_features: (B, 64, H, W) - local features
        """
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class CoefficientPrediction(nn.Module):
    """
    Predicts bilateral grid coefficients from combined local and global features.
    """
    
    def __init__(self, in_channels=64, grid_depth=8, n_output_channels=3):
        super(CoefficientPrediction, self).__init__()
        
        # Number of affine coefficients: 
        # For each output channel, we need 4 coefficients (3 for RGB input + 1 bias)
        self.n_coeffs = n_output_channels * 4  # 12 for RGB output
        self.grid_depth = grid_depth
        
        # Predict coefficients for all depth slices
        self.conv = nn.Conv2d(in_channels, self.n_coeffs * grid_depth, kernel_size=1, padding=0)
        
        # Initialize to identity transformation
        self._initialize_identity()
        
    def _initialize_identity(self):
        """Initialize weights to produce identity transformation."""
        with torch.no_grad():
            self.conv.weight.data.zero_()
            self.conv.bias.data.zero_()
            
            # Set diagonal elements to 1 for identity mapping
            # Layout: [r_r, r_g, r_b, r_o, g_r, g_g, g_b, g_o, b_r, b_g, b_b, b_o] per depth
            for d in range(self.grid_depth):
                offset = d * 12
                self.conv.bias.data[offset + 0] = 1.0  # r_r = 1
                self.conv.bias.data[offset + 5] = 1.0  # g_g = 1
                self.conv.bias.data[offset + 10] = 1.0  # b_b = 1
    
    def forward(self, x):
        """
        Args:
            x: (B, 64, H, W) - combined features
        
        Returns:
            grid: (B, 12, D, H, W) - bilateral grid of affine coefficients
        """
        batch_size = x.shape[0]
        h, w = x.shape[2], x.shape[3]
        
        # Predict coefficients
        x = self.conv(x)  # (B, 12*D, H, W)
        
        # Reshape to bilateral grid format
        x = x.view(batch_size, self.n_coeffs, self.grid_depth, h, w)
        
        return x


class HDRNet(nn.Module):
    """
    HDRNet: Deep Bilateral Learning for Real-Time Image Enhancement
    
    Architecture:
    1. Low-resolution stream processes downsampled input to predict bilateral grid
    2. Guide network produces guidance map from full-resolution input
    3. Bilateral slicing applies grid transformation to full-resolution image
    """
    
    def __init__(self, 
                 low_res_size=256,
                 base_features=8,
                 grid_depth=8,
                 use_guide_nn=True):
        """
        Args:
            low_res_size: Size of low resolution input (will be resized to this)
            base_features: Base number of features (multiplied in deeper layers)
            grid_depth: Depth of the bilateral grid
            use_guide_nn: Whether to use learned guide or luminance
        """
        super(HDRNet, self).__init__()
        
        self.low_res_size = low_res_size
        self.grid_depth = grid_depth
        self.use_guide_nn = use_guide_nn
        
        # Spatial feature stream
        self.spatial_features = SpatialFeatures(in_channels=3, base_features=base_features)
        
        # Global feature stream  
        self.global_features = GlobalFeatures(in_channels=base_features * 8)
        
        # Local feature stream
        self.local_features = LocalFeatures(in_channels=base_features * 8)
        
        # Coefficient prediction
        self.coeff_prediction = CoefficientPrediction(
            in_channels=base_features * 8, 
            grid_depth=grid_depth
        )
        
        # Guide network
        if use_guide_nn:
            self.guide_nn = GuideNN(in_channels=3)
        else:
            self.guide_nn = None
        
        # Bilateral slice and apply
        self.bilateral_slice_apply = BilateralSliceApply()
        
    def _compute_luminance(self, x):
        """Compute luminance as simple guidance."""
        # Standard luminance weights
        weights = torch.tensor([0.299, 0.587, 0.114], device=x.device)
        weights = weights.view(1, 3, 1, 1)
        return torch.sum(x * weights, dim=1, keepdim=True)
    
    def forward(self, full_res, low_res=None, use_identity=False):
        """
        Args:
            full_res: (B, 3, H, W) - full resolution input image
            low_res: (B, 3, h, w) - low resolution input (optional, will be computed if None)
            use_identity: If True, apply identity transform (for testing untrained model)
        
        Returns:
            output: (B, 3, H, W) - enhanced full resolution image
        """
        # If using identity mode, apply simple enhancement instead of untrained network
        if use_identity:
            return self._apply_simple_enhancement(full_res)
        
        # Prepare low resolution input
        if low_res is None:
            low_res = F.interpolate(
                full_res, 
                size=(self.low_res_size, self.low_res_size), 
                mode='bilinear', 
                align_corners=False
            )
        
        # Extract spatial features
        spatial_feat = self.spatial_features(low_res)  # (B, 64, H/16, W/16)
        
        # Extract global features
        global_feat = self.global_features(spatial_feat)  # (B, 64)
        
        # Extract local features  
        local_feat = self.local_features(spatial_feat)  # (B, 64, H/16, W/16)
        
        # Combine local and global features
        # Broadcast global features spatially
        global_feat_spatial = global_feat.unsqueeze(-1).unsqueeze(-1)  # (B, 64, 1, 1)
        global_feat_spatial = global_feat_spatial.expand_as(local_feat)  # (B, 64, H/16, W/16)
        
        # Fuse features (addition with ReLU)
        fused_feat = F.relu(local_feat + global_feat_spatial)
        
        # Predict bilateral grid coefficients
        grid = self.coeff_prediction(fused_feat)  # (B, 12, D, H/16, W/16)
        
        # Compute guidance map
        if self.use_guide_nn:
            guide = self.guide_nn(full_res)  # (B, 1, H, W)
        else:
            guide = self._compute_luminance(full_res)  # (B, 1, H, W)
        
        # Apply bilateral slicing transformation
        output = self.bilateral_slice_apply(grid, guide, full_res)
        
        # Clamp output to valid range
        output = torch.clamp(output, 0, 1)
        
        return output
    
    def _apply_simple_enhancement(self, x):
        """
        Apply simple auto-enhancement without using the neural network.
        This works without training and provides basic improvements.
        """
        # Auto-levels: stretch histogram to use full range
        batch_size = x.shape[0]
        
        # Per-image normalization
        outputs = []
        for i in range(batch_size):
            img = x[i]  # (3, H, W)
            
            # Calculate min/max per channel
            mins = img.view(3, -1).min(dim=1)[0].view(3, 1, 1)
            maxs = img.view(3, -1).max(dim=1)[0].view(3, 1, 1)
            
            # Avoid division by zero
            range_vals = maxs - mins
            range_vals = torch.clamp(range_vals, min=0.01)
            
            # Stretch to [0, 1]
            normalized = (img - mins) / range_vals
            
            # Apply gentle S-curve for contrast
            # Using sigmoid-like transformation
            enhanced = normalized ** 0.9  # Slight gamma correction
            
            # Boost saturation slightly
            gray = 0.299 * enhanced[0] + 0.587 * enhanced[1] + 0.114 * enhanced[2]
            gray = gray.unsqueeze(0)
            saturation_boost = 1.1
            enhanced = gray + saturation_boost * (enhanced - gray)
            
            enhanced = torch.clamp(enhanced, 0, 1)
            outputs.append(enhanced)
        
        return torch.stack(outputs, dim=0)
    
    def get_grid(self, full_res, low_res=None):
        """
        Get the bilateral grid (for visualization/debugging).
        """
        if low_res is None:
            low_res = F.interpolate(
                full_res, 
                size=(self.low_res_size, self.low_res_size), 
                mode='bilinear', 
                align_corners=False
            )
        
        spatial_feat = self.spatial_features(low_res)
        global_feat = self.global_features(spatial_feat)
        local_feat = self.local_features(spatial_feat)
        
        global_feat_spatial = global_feat.unsqueeze(-1).unsqueeze(-1)
        global_feat_spatial = global_feat_spatial.expand_as(local_feat)
        fused_feat = F.relu(local_feat + global_feat_spatial)
        
        grid = self.coeff_prediction(fused_feat)
        
        return grid
    
    def get_guide(self, full_res):
        """
        Get the guidance map (for visualization/debugging).
        """
        if self.use_guide_nn:
            return self.guide_nn(full_res)
        else:
            return self._compute_luminance(full_res)


class HDRNetCurves(nn.Module):
    """
    HDRNet variant using parametric curves instead of full bilateral grid.
    Lighter weight for simpler image adjustments.
    """
    
    def __init__(self, num_control_points=16):
        super(HDRNetCurves, self).__init__()
        
        self.num_points = num_control_points
        
        # Simple encoder
        self.encoder = nn.Sequential(
            ConvBlock(3, 16, kernel_size=3, stride=2, padding=1),
            ConvBlock(16, 32, kernel_size=3, stride=2, padding=1),
            ConvBlock(32, 64, kernel_size=3, stride=2, padding=1),
            ConvBlock(64, 128, kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d(1),
        )
        
        # Curve prediction (3 channels x num_control_points)
        self.curve_fc = nn.Linear(128, 3 * num_control_points)
        
        # Initialize to identity curve
        self._init_identity()
    
    def _init_identity(self):
        """Initialize to identity tone curves."""
        with torch.no_grad():
            self.curve_fc.weight.data.zero_()
            # Identity: evenly spaced control points from 0 to 1
            identity_curve = torch.linspace(0, 1, self.num_points)
            self.curve_fc.bias.data = identity_curve.repeat(3)
    
    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) - input image
        
        Returns:
            output: (B, 3, H, W) - enhanced image
        """
        batch_size = x.shape[0]
        
        # Encode image
        features = self.encoder(x).squeeze(-1).squeeze(-1)  # (B, 128)
        
        # Predict curves
        curves = self.curve_fc(features)  # (B, 3 * num_points)
        curves = curves.view(batch_size, 3, self.num_points)  # (B, 3, num_points)
        curves = torch.sigmoid(curves)  # Ensure valid output range
        
        # Apply curves using linear interpolation
        output = self._apply_curves(x, curves)
        
        return output
    
    def _apply_curves(self, x, curves):
        """Apply tone curves to input image."""
        batch_size, _, h, w = x.shape
        
        # Control point positions (uniform in [0, 1])
        positions = torch.linspace(0, 1, self.num_points, device=x.device)
        
        # For each channel, interpolate the curve
        outputs = []
        for c in range(3):
            channel = x[:, c:c+1, :, :]  # (B, 1, H, W)
            curve = curves[:, c, :]  # (B, num_points)
            
            # Flatten spatial dimensions
            channel_flat = channel.view(batch_size, -1)  # (B, H*W)
            
            # Find interpolation positions
            # Scale input to [0, num_points-1] for indexing
            scaled_input = channel_flat * (self.num_points - 1)
            lower_idx = torch.floor(scaled_input).long().clamp(0, self.num_points - 2)
            upper_idx = lower_idx + 1
            
            # Interpolation weight
            weight = scaled_input - lower_idx.float()
            
            # Gather curve values
            lower_vals = torch.gather(curve, 1, lower_idx)
            upper_vals = torch.gather(curve, 1, upper_idx)
            
            # Linear interpolation
            interpolated = lower_vals * (1 - weight) + upper_vals * weight
            
            # Reshape back
            outputs.append(interpolated.view(batch_size, 1, h, w))
        
        return torch.cat(outputs, dim=1)


def create_hdrnet(config=None):
    """
    Factory function to create HDRNet model.
    
    Args:
        config: Optional configuration dict with keys:
            - low_res_size: int (default 256)
            - base_features: int (default 8)
            - grid_depth: int (default 8)
            - use_guide_nn: bool (default True)
    
    Returns:
        HDRNet model instance
    """
    if config is None:
        config = {}
    
    return HDRNet(
        low_res_size=config.get('low_res_size', 256),
        base_features=config.get('base_features', 8),
        grid_depth=config.get('grid_depth', 8),
        use_guide_nn=config.get('use_guide_nn', True)
    )
