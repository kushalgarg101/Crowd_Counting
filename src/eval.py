import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

def evaluate(model, loader, device: str, save_visuals_dir: str|None =None, max_visuals=5):
    model.to(device)
    model.eval()
    mae_sum = 0.0
    mse_sum = 0.0
    n_images = 0
    visuals_saved = 0
    os.makedirs(save_visuals_dir, exist_ok=True) if save_visuals_dir else None

    with torch.no_grad():
        for imgs, gts in loader:
            imgs = imgs.to(device)
            gts = gts.to(device)
            preds = model(imgs)

            # counts per image
            pred_counts = preds.sum(dim=(2,3)).squeeze(1).cpu().numpy()
            gt_counts = gts.sum(dim=(2,3)).squeeze(1).cpu().numpy()

            mae_sum += np.sum(np.abs(pred_counts - gt_counts))
            mse_sum += np.sum((pred_counts - gt_counts) ** 2)
            n_images += imgs.shape[0]

            if save_visuals_dir and visuals_saved < max_visuals:
                for i in range(min(imgs.shape[0], max_visuals - visuals_saved)):
                    img_np = imgs[i].cpu().permute(1,2,0).numpy()  # H_t,W_t,3 (0..1)
                    gt_np = gts[i].cpu().squeeze(0).numpy()        # H_out,W_out
                    pred_np = preds[i].cpu().squeeze(0).numpy()    # H_out,W_out

                    # upsample densities to image size for display
                    H_t, W_t = img_np.shape[0], img_np.shape[1]
                    gt_up = F.interpolate(torch.from_numpy(gt_np).unsqueeze(0).unsqueeze(0),
                                         size=(H_t, W_t), mode='bilinear').squeeze().numpy()
                    pred_up = F.interpolate(torch.from_numpy(pred_np).unsqueeze(0).unsqueeze(0),
                                           size=(H_t, W_t), mode='bilinear').squeeze().numpy()

                    fig, ax = plt.subplots(1,3, figsize=(12,4))
                    ax[0].imshow(np.clip(img_np,0,1))
                    ax[0].set_title('Image'); ax[0].axis('off')
                    ax[1].imshow(np.clip(img_np,0,1)); ax[1].imshow(gt_up, cmap='hot', alpha=0.5)
                    ax[1].set_title(f'GT count={gt_counts[i]:.1f}'); ax[1].axis('off')
                    ax[2].imshow(np.clip(img_np,0,1)); ax[2].imshow(pred_up, cmap='hot', alpha=0.5)
                    ax[2].set_title(f'Pred count={pred_counts[i]:.2f}'); ax[2].axis('off')
                    fname = os.path.join(save_visuals_dir, f'viz_{visuals_saved}.png')
                    plt.savefig(fname, bbox_inches='tight')
                    plt.close(fig)
                    visuals_saved += 1
                    if visuals_saved >= max_visuals:
                        break

    mae = mae_sum / max(1, n_images)
    rmse = np.sqrt(mse_sum / max(1, n_images))
    return mae, rmse

if __name__ == '__main__':
    from torch.utils.data import DataLoader
    from dataset import Input_Data, collate_resize
    from model import MSCNN
    from PIL import Image

    val_img_dir_A = r"D:\crowd_counts\Data\ShanghaiTech\part_A\test_data"
    val_den_dir_A = r"D:\crowd_counts\Data\ShanghaiTech\part_A\test_data\density_maps"
    CKPT_PATH = r"D:\crowd_counts\src\mscnn_best_epoch3_mae169.161.pth"

    modl = MSCNN()
    val_ds_partA = Input_Data(val_img_dir_A, val_den_dir_A)
    val_loader = DataLoader(val_ds_partA, batch_size=8, shuffle=False,
                            collate_fn=lambda b: collate_resize(b, target_size=(256,256), downsample_factor=4))
    
    DEVICE = "cpu"

    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    state = ckpt.get("model_state") or ckpt.get("state_dict") or ckpt
    print(state.items())

    # state = {k.replace("module.", ""): v for k, v in state.items()}
    # new_state = {}
    # for k, v in state.items():
    #     new_k = k.replace("module.", "")
    #     new_state[new_k] = v

    # modl.load_state_dict(new_state)

    # mae, rmse = evaluate(modl, val_loader, device=DEVICE, save_visuals_dir="eval_viz", max_visuals=10)
    # print(f"MAE: {mae:.4f}, RMSE: {rmse:.4f}")