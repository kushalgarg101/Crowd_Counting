import torch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch.nn.functional as F
from torch.nn import Module
from typing import Literal
import os
import sys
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

def model_inference(image: str, model_infer: Module = MSCNN(), DEVICE: Literal['cpu', 'cuda'] = 'cpu', model_weights: str = r"/model/mscnn_best_epoch5_mae144.143.pth"):
    CKPT_PATH = model_weights
    ckpt = torch.load(CKPT_PATH, map_location= DEVICE)
    state = ckpt.get("model_state") or ckpt.get("state_dict") or ckpt
    state = {k.replace("module.", ""): v for k, v in state.items()}
    new_state = {}
    for k, v in state.items():
        new_k = k.replace("module.", "")
        new_state[new_k] = v

    model_infer.load_state_dict(new_state)
    
    img = Image.open(image)
    img = img.convert("RGB")
    img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0 #[C,H,W]
    img = img.float()
    img_batch_dim = img.unsqueeze(0)
    print(img_batch_dim.shape) #[B,C,H,W]
    img_res = F.interpolate(img_batch_dim, size=(256, 256), mode='bilinear', align_corners=False)
    print(img_res.shape)
    img_res.to(DEVICE)
    model_infer.to(DEVICE)
    model_infer.eval()
    with torch.no_grad():
        preds = model_infer(img_res)
        pred_counts = preds.sum(dim=(2,3)).squeeze(1).cpu().numpy()
        img_unbatch = img_res.squeeze(0)
        img_np = img_unbatch.cpu().permute(1,2,0).numpy()
        pred_np = preds.cpu().squeeze(0).numpy()
        H_t, W_t = img_np.shape[0], img_np.shape[1]

        pred_up = F.interpolate(torch.from_numpy(pred_np).unsqueeze(0),
                                    size=(H_t, W_t), mode='bilinear').squeeze().numpy()
        
        fig, ax = plt.subplots(1,2, figsize=(12,4))
        ax[0].imshow(np.clip(img_np,0,1))
        ax[0].set_title('Image'); ax[0].axis('off')
        ax[1].imshow(np.clip(img_np,0,1)); ax[1].imshow(pred_up, cmap='hot', alpha=0.5)
        ax[1].set_title(f'Pred count={pred_counts[0]:.2f}'); ax[1].axis('off')

        output_dir = "inference_output"
        os.makedirs(output_dir, exist_ok=True)
        filename = os.path.basename(image)
        filename = os.path.splitext(filename)[0]
        filename = filename.rsplit('.', 1)[0]
        output_path = os.path.join(output_dir, filename + '.png')
        plt.savefig(output_path , bbox_inches='tight')
        plt.close(fig)

        return output_path