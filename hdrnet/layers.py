"""
HDRNet Özel Katmanlar
Deep Bilateral Learning için bilateral grid işlemleri ve slicing implementasyonu.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class BilateralSlice(nn.Module):
    """
    Bilateral Slicing işlemi.
    Guidance map kullanarak bilateral grid’den affine katsayıları keser.
    """
    
    def __init__(self):
        super(BilateralSlice, self).__init__()
    
    def forward(self, grid, guide):
        """
        Args:
            grid: (B, C, D, H, W) - affine katsayıları içeren bilateral grid
            guide: (B, 1, H_full, W_full) - guidance map ([0, 1] aralığında normalize)

        Returns:
            output: (B, C, H_full, W_full) - kesilmiş affine katsayılar
        """
        device = grid.device
        batch_size, coeffs, grid_d, grid_h, grid_w = grid.shape
        _, _, full_h, full_w = guide.shape
        
        # Koordinat gridleri oluştur
        # grid_sample için X ve Y koordinatları [-1, 1] aralığında normalize edilir
        xx = torch.linspace(-1, 1, full_w, device=device)
        yy = torch.linspace(-1, 1, full_h, device=device)
        
        # Guide'dan gelen Z koordinatı, [-1, 1] aralığına ölçeklenir
        guide_scaled = guide * 2 - 1  # (B, 1, H_full, W_full)
        
        # Meshgrid oluştur
        grid_y, grid_x = torch.meshgrid(yy, xx, indexing='ij')
        grid_x = grid_x.unsqueeze(0).unsqueeze(-1).expand(batch_size, full_h, full_w, 1)
        grid_y = grid_y.unsqueeze(0).unsqueeze(-1).expand(batch_size, full_h, full_w, 1)
        grid_z = guide_scaled.permute(0, 2, 3, 1)  # (B, H_full, W_full, 1)
        
        # Sampling grid: (B, H_full, W_full, 3) -> (x, y, z)
        sample_grid = torch.cat([grid_x, grid_y, grid_z], dim=-1)
        
        # grid_sample fonksiyonu (B, C, D, H, W) ve (B, D_out, H_out, W_out, 3) bekler
        # Biz her (x, y) konumu için guide'dan gelen z ile örnekleme yapmak istiyoruz
        # 3D örnekleme için reshape yapılır
        sample_grid = sample_grid.unsqueeze(1)  # (B, 1, H_full, W_full, 3)
        
        # Bilateral grid’den örnekleme yapılır
        output = F.grid_sample(
            grid, 
            sample_grid, 
            mode='bilinear', 
            padding_mode='border', 
            align_corners=True
        )
        
        # Çıktı boyutu: (B, C, 1, H_full, W_full)
        output = output.squeeze(2)  # (B, C, H_full, W_full)
        
        return output


class BilateralSliceApply(nn.Module):
    """
    Kesilmiş affine dönüşümü giriş görüntüsüne uygular.
    """
    
    def __init__(self):
        super(BilateralSliceApply, self).__init__()
        self.slice = BilateralSlice()
    
    def forward(self, grid, guide, input_image):
        """
        Args:
            grid: (B, 12, D, H, W) - bilateral grid (3 çıkış kanalı x 4 katsayı)
            guide: (B, 1, H_full, W_full) - guidance map
            input_image: (B, 3, H_full, W_full) - giriş RGB görüntü

        Returns:
            output: (B, 3, H_full, W_full) - dönüştürülmüş görüntü
        """
        # Guide kullanılarak grid kesilir
        coeffs = self.slice(grid, guide)  # (B, 12, H_full, W_full)
        
        # Piksel bazlı affine dönüşüm uygulanır
        # coeffs düzeni: [r_r, r_g, r_b, r_o, g_r, g_g, g_b, g_o, b_r, b_g, b_b, b_o]
        # Her çıkış kanalı için: out_c = sum(coeff_c_i * in_i) + offset_c
        
        batch_size = input_image.shape[0]
        
        # Katsayıları matris çarpımı için yeniden şekillendir
        # (B, 12, H, W) -> (B, 3, 4, H, W)
        coeffs = coeffs.view(batch_size, 3, 4, coeffs.shape[2], coeffs.shape[3])
        
        # Ağırlıklar ve bias’lar ayrılır
        weights = coeffs[:, :, :3, :, :]  # (B, 3, 3, H, W)
        biases = coeffs[:, :, 3:, :, :]   # (B, 3, 1, H, W)
        
        # Dönüşüm uygulanır: out = weights @ input + biases
        input_expanded = input_image.unsqueeze(2)
        
        # Eleman bazlı çarpım ve toplama işlemi yapılır
        output = torch.sum(weights * input_expanded, dim=2) + biases.squeeze(2)
        
        return output


class ConvBlock(nn.Module):
    """
    Opsiyonel batch normalization ve aktivasyon içeren convolution bloğu.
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
    Opsiyonel batch normalization ve aktivasyon içeren fully connected katman.
    BatchNorm yerine LayerNorm kullanılır (batch_size=1 problemi için).
    """
    
    def __init__(self, in_features, out_features, use_bn=True, activation='relu'):
        super(FC, self).__init__()
        
        layers = [nn.Linear(in_features, out_features, bias=not use_bn)]
        
        if use_bn:
            # BatchNorm yerine LayerNorm kullanılır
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
    Guide Network - tam çözünürlüklü girişten guidance map öğrenir.
    Her piksel için yoğunluk (intensity) değeri üretir.
    """
    
    def __init__(self, in_channels=3, num_features=16):
        super(GuideNN, self).__init__()
        
        self.conv1 = ConvBlock(in_channels, num_features, kernel_size=1, padding=0, use_bn=False)
        self.conv2 = nn.Conv2d(num_features, 1, kernel_size=1, padding=0)
        
        # İlk conv katmanı luminance benzeri olacak şekilde başlatılır
        self._initialize_weights()
    
    def _initialize_weights(self):
        with torch.no_grad():
            self.conv1.block[0].weight.data.normal_(0, 0.01)
            self.conv1.block[0].bias.data.zero_()
    
    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) - tam çözünürlüklü giriş görüntüsü

        Returns:
            guide: (B, 1, H, W) - [0, 1] aralığında guidance map
        """
        x = self.conv1(x)
        x = self.conv2(x)
        x = torch.sigmoid(x)
        return x


class PointwiseNN(nn.Module):
    """
    Guidance hesaplamak için kullanılan pointwise neural network.
    Basit GuideNN'e göre daha esnek ve güçlüdür.
    """
    
    def __init__(self, in_channels=3, num_features=16, num_layers=3):
        super(PointwiseNN, self).__init__()
        
        layers = []
        
        # İlk katman
        layers.append(ConvBlock(in_channels, num_features, kernel_size=1, padding=0, use_bn=False))
        
        # Orta katmanlar
        for _ in range(num_layers - 2):
            layers.append(ConvBlock(num_features, num_features, kernel_size=1, padding=0, use_bn=False))
        
        # Son katman
        layers.append(nn.Conv2d(num_features, 1, kernel_size=1, padding=0))
        layers.append(nn.Sigmoid())
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)