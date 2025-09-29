import torch
import torch.nn as nn

class MSB(nn.Module):
    """Multi-Scale Blob: parallel conv branches with different kernel sizes.

    Args:
        in_channels: input channels
        kernel_sizes: list of ints, e.g. [9,7,5,3]
        out_per_branch: number of output channels for each branch
    Output channels = out_per_branch * len(kernel_sizes)

    BatchNorm2d is applied after each Conv2d and before ReLU.
    """

    def __init__(self, in_channels, kernel_sizes, out_per_branch):
        super(MSB, self).__init__()

        self.branches = nn.ModuleList()
        for k in kernel_sizes:
            pad = k // 2
            self.branches.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_per_branch, kernel_size=k, padding=pad),
                    nn.BatchNorm2d(out_per_branch),
                    nn.ReLU(inplace=True),
                )
            )

    def forward(self, x):
        outs = [b(x) for b in self.branches]
        return torch.cat(outs, dim=1)


class MSCNN(nn.Module):
    """PyTorch implementation of the MSCNN architecture (Zeng et al.).

    BatchNorm added after conv layers (before activations) as described above.
    """

    def __init__(self):
        super(MSCNN, self).__init__()

        # feature remap: Conv(3->64, 9x9) + BN + ReLU
        self.feature_remap = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=9, padding=4),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # MSB1: in=64, 4 branches: 9,7,5,3 each 16 -> out=64
        self.msb1 = MSB(64, kernel_sizes=[9, 7, 5, 3], out_per_branch=16)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # MSB2a: in=64, 4 branches each 32 -> out=128
        self.msb2a = MSB(64, kernel_sizes=[9, 7, 5, 3], out_per_branch=32)
        # MSB2b: in=128, 4 branches each 32 -> out=128
        self.msb2b = MSB(128, kernel_sizes=[9, 7, 5, 3], out_per_branch=32)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # MSB3a: in=128, 3 branches: 7,5,3 each 64 -> out=192
        self.msb3a = MSB(128, kernel_sizes=[7, 5, 3], out_per_branch=64)
        # MSB3b: in=192, same config -> out=192
        self.msb3b = MSB(192, kernel_sizes=[7, 5, 3], out_per_branch=64)

        # density regression: 1x1 convs
        # Add BatchNorm after the 192->1000 conv, before ReLU.
        # Do not add BN after final 1000->1 conv to keep direct regression to density values.
        self.regressor = nn.Sequential(
            nn.Conv2d(192, 1000, kernel_size=1),
            nn.BatchNorm2d(1000),
            nn.ReLU(inplace=True),
            nn.Conv2d(1000, 1, kernel_size=1),
            nn.ReLU(inplace=True),  # encourage non-negativity
        )

    def forward(self, x):
        # x: (B, 3, H, W)
        x = self.feature_remap(x)     # -> (B, 64, H, W)
        x = self.msb1(x)             # -> (B, 64, H, W)
        x = self.pool1(x)            # -> (B, 64, H/2, W/2)

        x = self.msb2a(x)            # -> (B, 128, H/2, W/2)
        x = self.msb2b(x)            # -> (B, 128, H/2, W/2)
        x = self.pool2(x)            # -> (B, 128, H/4, W/4)

        x = self.msb3a(x)            # -> (B, 192, H/4, W/4)
        x = self.msb3b(x)            # -> (B, 192, H/4, W/4)

        x = self.regressor(x)        # -> (B, 1, H/4, W/4)
        return x

if __name__ == '__main__':
    pass
    # quick smoke test to show shapes
    # model = MSCNN()
    # model.eval()

    # inp = torch.randn(1, 3, 767, 1024)
    # out = model(inp)
    # print('Input shape:', inp.shape) #torch.Size([1, 3, 256, 256])
    # print('Output shape:', out.shape) #torch.Size([1, 1, 64, 64])
    # print('Predicted count (sum over density map):', out.sum().item())