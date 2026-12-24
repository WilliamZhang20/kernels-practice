
import torch
import torch.nn as nn
# Standard convolution neural network example

# implicit GEMM in PyTorch

class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=1):
        super().__init__()



