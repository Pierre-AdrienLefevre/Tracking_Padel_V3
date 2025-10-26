"""
Device detection utility for TrackNetV3
Automatically selects MPS (Apple Silicon), CUDA (NVIDIA), or CPU
"""

import torch

def get_device():
    """
    Detect and return the best available device.

    Priority: MPS (Mac) > CUDA (NVIDIA) > CPU

    Returns:
        torch.device: The selected device
    """
    if torch.backends.mps.is_available():
        device = torch.device('mps')
        device_name = "MPS (Apple Silicon)"
    elif torch.cuda.is_available():
        device = torch.device('cuda')
        device_name = f"CUDA (GPU: {torch.cuda.get_device_name(0)})"
    else:
        device = torch.device('cpu')
        device_name = "CPU"

    return device, device_name
