"""
TrackNetV3 Model Architecture
Adapted from TracknetV3/model.py with U-Net style skip connections
"""
import torch
import torch.nn as nn


class Conv2DBlock(nn.Module):
    """Conv2D + BN + ReLU"""
    def __init__(self, in_dim, out_dim, **kwargs):
        super(Conv2DBlock, self).__init__(**kwargs)
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding='same', bias=False)
        self.bn = nn.BatchNorm2d(out_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class Double2DConv(nn.Module):
    """Conv2DBlock x 2"""
    def __init__(self, in_dim, out_dim):
        super(Double2DConv, self).__init__()
        self.conv_1 = Conv2DBlock(in_dim, out_dim)
        self.conv_2 = Conv2DBlock(out_dim, out_dim)

    def forward(self, x):
        x = self.conv_1(x)
        x = self.conv_2(x)
        return x


class Triple2DConv(nn.Module):
    """Conv2DBlock x 3"""
    def __init__(self, in_dim, out_dim):
        super(Triple2DConv, self).__init__()
        self.conv_1 = Conv2DBlock(in_dim, out_dim)
        self.conv_2 = Conv2DBlock(out_dim, out_dim)
        self.conv_3 = Conv2DBlock(out_dim, out_dim)

    def forward(self, x):
        x = self.conv_1(x)
        x = self.conv_2(x)
        x = self.conv_3(x)
        return x


class TrackNetV3(nn.Module):
    """
    TrackNetV3: U-Net style encoder-decoder with skip connections

    Args:
        in_dim: Number of input channels (depends on sequence length and background mode)
        out_dim: Number of output channels (equal to sequence length)

    Input shapes (examples):
        - seq_len=8, bg_mode='': (N, 24, 288, 512) - 8 frames x RGB
        - seq_len=8, bg_mode='concat': (N, 27, 288, 512) - 8 frames x RGB + 1 background x RGB
        - seq_len=8, bg_mode='subtract': (N, 8, 288, 512) - 8 difference frames

    Output shape: (N, seq_len, 288, 512) - Heatmap for each frame in sequence
    """
    def __init__(self, in_dim, out_dim):
        super(TrackNetV3, self).__init__()
        # Encoder (downsampling path)
        self.down_block_1 = Double2DConv(in_dim, 64)        # (N,  64, 288, 512)
        self.down_block_2 = Double2DConv(64, 128)           # (N, 128, 144, 256)
        self.down_block_3 = Triple2DConv(128, 256)          # (N, 256,  72, 128)

        # Bottleneck
        self.bottleneck = Triple2DConv(256, 512)            # (N, 512,  36,  64)

        # Decoder (upsampling path) with skip connections
        self.up_block_1 = Triple2DConv(768, 256)            # 512 + 256 from skip
        self.up_block_2 = Double2DConv(384, 128)            # 256 + 128 from skip
        self.up_block_3 = Double2DConv(192, 64)             # 128 + 64 from skip

        # Final prediction layer
        self.predictor = nn.Conv2d(64, out_dim, (1, 1))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Encoder path (save skip connections)
        x1 = self.down_block_1(x)                                       # (N,  64, 288, 512)
        x = nn.MaxPool2d((2, 2), stride=(2, 2))(x1)                     # (N,  64, 144, 256)

        x2 = self.down_block_2(x)                                       # (N, 128, 144, 256)
        x = nn.MaxPool2d((2, 2), stride=(2, 2))(x2)                     # (N, 128,  72, 128)

        x3 = self.down_block_3(x)                                       # (N, 256,  72, 128)
        x = nn.MaxPool2d((2, 2), stride=(2, 2))(x3)                     # (N, 256,  36,  64)

        # Bottleneck
        x = self.bottleneck(x)                                          # (N, 512,  36,  64)

        # Decoder path (with skip connections)
        x = torch.cat([nn.Upsample(scale_factor=2)(x), x3], dim=1)      # (N, 768,  72, 128)
        x = self.up_block_1(x)                                          # (N, 256,  72, 128)

        x = torch.cat([nn.Upsample(scale_factor=2)(x), x2], dim=1)      # (N, 384, 144, 256)
        x = self.up_block_2(x)                                          # (N, 128, 144, 256)

        x = torch.cat([nn.Upsample(scale_factor=2)(x), x1], dim=1)      # (N, 192, 288, 512)
        x = self.up_block_3(x)                                          # (N,  64, 288, 512)

        # Prediction
        x = self.predictor(x)                                           # (N, out_dim, 288, 512)
        x = self.sigmoid(x)                                             # (N, out_dim, 288, 512)
        return x


class Conv1DBlock(nn.Module):
    """Conv1D + LeakyReLU"""
    def __init__(self, in_dim, out_dim, **kwargs):
        super(Conv1DBlock, self).__init__(**kwargs)
        self.conv = nn.Conv1d(in_dim, out_dim, kernel_size=3, padding='same', bias=True)
        self.relu = nn.LeakyReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        return x


class Double1DConv(nn.Module):
    """Conv1DBlock x 2"""
    def __init__(self, in_dim, out_dim):
        super(Double1DConv, self).__init__()
        self.conv_1 = Conv1DBlock(in_dim, out_dim)
        self.conv_2 = Conv1DBlock(out_dim, out_dim)

    def forward(self, x):
        x = self.conv_1(x)
        x = self.conv_2(x)
        return x


class InpaintNet(nn.Module):
    """
    InpaintNet: Trajectory rectification network

    Takes predicted trajectory coordinates and inpainting masks,
    outputs rectified coordinates.

    Input:
        - x: Predicted coordinates (N, L, 2) where L is sequence length
        - m: Inpaint mask (N, L, 1) where 1 indicates positions to inpaint

    Output:
        - Rectified coordinates (N, L, 2)
    """
    def __init__(self):
        super(InpaintNet, self).__init__()
        # Encoder
        self.down_1 = Conv1DBlock(3, 32)        # 2 coords + 1 mask = 3 channels
        self.down_2 = Conv1DBlock(32, 64)
        self.down_3 = Conv1DBlock(64, 128)

        # Bottleneck
        self.buttleneck = Double1DConv(128, 256)

        # Decoder with skip connections
        self.up_1 = Conv1DBlock(384, 128)       # 256 + 128 from skip
        self.up_2 = Conv1DBlock(192, 64)        # 128 + 64 from skip
        self.up_3 = Conv1DBlock(96, 32)         # 64 + 32 from skip

        # Final prediction
        self.predictor = nn.Conv1d(32, 2, 3, padding='same')
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, m):
        """
        Args:
            x: Coordinates tensor (N, L, 2)
            m: Mask tensor (N, L, 1)

        Returns:
            Inpainted coordinates (N, L, 2)
        """
        x = torch.cat([x, m], dim=2)                                   # (N, L, 3)
        x = x.permute(0, 2, 1)                                         # (N, 3, L)

        # Encoder with skip connections
        x1 = self.down_1(x)                                            # (N,  32, L)
        x2 = self.down_2(x1)                                           # (N,  64, L)
        x3 = self.down_3(x2)                                           # (N, 128, L)

        # Bottleneck
        x = self.buttleneck(x3)                                        # (N, 256, L)

        # Decoder with skip connections
        x = torch.cat([x, x3], dim=1)                                  # (N, 384, L)
        x = self.up_1(x)                                               # (N, 128, L)

        x = torch.cat([x, x2], dim=1)                                  # (N, 192, L)
        x = self.up_2(x)                                               # (N,  64, L)

        x = torch.cat([x, x1], dim=1)                                  # (N,  96, L)
        x = self.up_3(x)                                               # (N,  32, L)

        # Prediction
        x = self.predictor(x)                                          # (N,   2, L)
        x = self.sigmoid(x)                                            # (N,   2, L)
        x = x.permute(0, 2, 1)                                         # (N,   L, 2)
        return x


def get_model(model_name, seq_len=None, bg_mode=None):
    """
    Factory function to create TrackNetV3 models

    Args:
        model_name (str): 'TrackNet' or 'InpaintNet'
        seq_len (int): Length of input sequence (for TrackNet)
        bg_mode (str): Background mode (for TrackNet)
            - '': RGB frames only (seq_len * 3 channels)
            - 'subtract': Difference frames (seq_len channels)
            - 'subtract_concat': RGB + Difference (seq_len * 4 channels)
            - 'concat': RGB frames + Background (seq_len + 1) * 3 channels)

    Returns:
        torch.nn.Module: Model instance
    """
    if model_name == 'TrackNet':
        if bg_mode == 'subtract':
            model = TrackNetV3(in_dim=seq_len, out_dim=seq_len)
        elif bg_mode == 'subtract_concat':
            model = TrackNetV3(in_dim=seq_len*4, out_dim=seq_len)
        elif bg_mode == 'concat':
            model = TrackNetV3(in_dim=(seq_len+1)*3, out_dim=seq_len)
        else:
            model = TrackNetV3(in_dim=seq_len*3, out_dim=seq_len)
    elif model_name == 'InpaintNet':
        model = InpaintNet()
    else:
        raise ValueError(f'Invalid model name: {model_name}')

    return model