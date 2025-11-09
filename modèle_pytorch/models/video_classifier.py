import torch
import torch.nn as nn
from .components import Conv2Plus1D, ResidualMain, ResizeVideo

class VideoClassifier(nn.Module):
    def __init__(self, num_classes=10, input_frames=10, height=224, width=224):
        super().__init__()
        self.resize1 = ResizeVideo(height // 2, width // 2)
        self.resize2 = ResizeVideo(height // 4, width // 4)
        self.resize3 = ResizeVideo(height // 8, width // 8)
        self.resize4 = ResizeVideo(height // 16, width // 16)

        self.initial = nn.Sequential(
            Conv2Plus1D(in_channels=3, out_channels=16, kernel_size=(3, 7, 7), padding='same'),
            nn.BatchNorm3d(16),
            nn.ReLU()
        )

        self.res_block1 = ResidualMain(16, 16, (3, 3, 3))
        self.res_block2 = ResidualMain(16, 32, (3, 3, 3))
        self.res_block3 = ResidualMain(32, 64, (3, 3, 3))
        self.res_block4 = ResidualMain(64, 128, (3, 3, 3))

        self.pool = nn.AdaptiveAvgPool3d(1)
        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        # x shape: (B, T, C, H, W)
        x = x.permute(0, 2, 1, 3, 4)  # Rearrange to (B, C, T, H, W)
        x = self.initial(x)           # Conv + BN + ReLU
        x = self.resize1(x)           # Downsample
        x = self.res_block1(x)
        x = self.resize2(x)
        x = self.res_block2(x)
        x = self.resize3(x)
        x = self.res_block3(x)
        x = self.resize4(x)
        x = self.res_block4(x)

        x = self.pool(x)              # (B, C, 1, 1, 1)
        x = self.flatten(x)           # (B, C)
        x = self.classifier(x)        # (B, num_classes)
        return x
        
def get_model(config):
    """
    Crée et retourne une instance du modèle VideoClassifier selon la configuration.
    
    Args:
        config: Dictionnaire de configuration avec les paramètres du modèle.
        
    Returns:
        Une instance du modèle VideoClassifier.
    """
    model = VideoClassifier(
        num_classes=config['model']['num_classes'],
        input_frames=config['model']['input_frames'],
        height=config['model']['height'],
        width=config['model']['width']
    )
    return model