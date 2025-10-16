import torch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch.nn.functional as F
from torch.nn import Module
from typing import Literal
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model import MSCNN

def model_inference(image: str, model_infer: Module = MSCNN(), DEVICE: Literal['cpu', 'cuda'] = 'cpu', model_weights: str = r"D:\Crowd_Counting\src\mscnn_best_epoch5_mae144.143.pth"):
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