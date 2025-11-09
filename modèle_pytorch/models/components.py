import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class Conv2Plus1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding='same'):
        super().__init__()
        spatial_kernel = (1, kernel_size[1], kernel_size[2])
        temporal_kernel = (kernel_size[0], 1, 1)

        self.seq = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=spatial_kernel,
                      padding=self._get_padding(spatial_kernel, padding)),
            nn.Conv3d(out_channels, out_channels, kernel_size=temporal_kernel,
                      padding=self._get_padding(temporal_kernel, padding))
        )

    def _get_padding(self, kernel_size, padding):
        if padding == 'same':
            return tuple(k // 2 for k in kernel_size)
        return 0

    def forward(self, x):
        return self.seq(x)


class ResidualMain(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv1 = Conv2Plus1D(in_channels, out_channels, kernel_size, padding='same')
        self.norm1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = Conv2Plus1D(out_channels, out_channels, kernel_size, padding='same')
        self.norm2 = nn.BatchNorm3d(out_channels)

        # Adapter la skip connection si nécessaire
        if in_channels != out_channels:
            self.residual = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual = nn.Identity()

    def forward(self, x):
        residual = self.residual(x)
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.norm2(out)
        out += residual
        out = self.relu(out)
        return out


class ResizeVideo(nn.Module):
    def __init__(self, height, width):
        super().__init__()
        self.height = height
        self.width = width

    def forward(self, video):
        # video: (B, C, T, H, W)
        B, C, T, H, W = video.shape
        video = rearrange(video, 'b c t h w -> (b t) c h w')
        video = F.interpolate(video, size=(self.height, self.width), mode='bilinear', align_corners=False)
        video = rearrange(video, '(b t) c h w -> b c t h w', b=B, t=T)
        return video