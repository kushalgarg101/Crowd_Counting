# train_mscnn_pipeline.py
import os
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset
from torch.optim.lr_scheduler import StepLR
from typing import Optional, Literal

from dataset import Input_Data, PatchAugmentedDataset, collate_resize
from model import MSCNN
from eval import evaluate

# ---------- Loss Function----------
def mse_loss(preds, gts):
    # preds, gts: (B,1,H_out,W_out)
    # Given in paper : L = (1/(2N)) * sum_i ||pred_i - gt_i||^2
    B = preds.shape[0]
    sq_sum = F.mse_loss(preds, gts, reduction='sum')
    return 0.5 * sq_sum / max(1, B)

# ----------Training----------
def train_pipeline(train_image_dir, train_density_dir, val_image_dir,
                   val_density_dir, train_image_dir_B, train_density_dir_B,
                   val_image_dir_B, val_density_dir_B,
                   target_size=(256,256),
                   downsample_factor=4,
                   batch_size=8,
                   num_epochs=30,
                   lr=1e-5,
                   device: Optional[Literal['cuda', 'cpu']] =None,
                   save_dir='./checkpoints',
                   vis_dir='./visuals'
):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') #type:ignore
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    # dataset + dataloader using your Input_Data (unchanged)
    train_ds_partA = Input_Data(train_image_dir, train_density_dir)
    val_ds_partA = Input_Data(val_image_dir, val_density_dir)
    
    train_ds_partB = Input_Data(train_image_dir_B, train_density_dir_B)
    val_ds_partB = Input_Data(val_image_dir_B, val_density_dir_B)

    aug_a_dataset = PatchAugmentedDataset(train_ds_partA, crop_scale=0.9, horizontal_flip=True)
    aug_b_dataset = PatchAugmentedDataset(train_ds_partB, crop_scale=0.9, horizontal_flip=True)

    combined_part_AB = ConcatDataset([aug_a_dataset, aug_b_dataset])
    combined_part_AB_val = ConcatDataset([val_ds_partA, val_ds_partB])

    collate = lambda batch: collate_resize(batch, target_size=target_size,
                                                    downsample_factor=downsample_factor,
    )

    train_loader = DataLoader(combined_part_AB, batch_size=batch_size, shuffle=True,
                              collate_fn=collate)
    val_loader = DataLoader(combined_part_AB_val, batch_size=batch_size, shuffle=False,
                            collate_fn=collate)

    # model, optimizer
    model = MSCNN().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = StepLR(optimizer, step_size=20, gamma=0.1)

    best_val_mae = float('inf')

    for epoch in range(1, num_epochs+1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for imgs_b, dens_b in train_loader:
            imgs_b = imgs_b.to(device)
            dens_b = dens_b.to(device)

            preds = model(imgs_b)
            loss = mse_loss(preds, dens_b)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1

        scheduler.step()
        train_loss = running_loss / max(1, n_batches)

        # evaluate
        val_mae, val_rmse = evaluate(model, val_loader, device, save_visuals_dir=vis_dir, max_visuals=6) #type:ignore
        dt = time.time() - t0
        print(f"Epoch {epoch:03d}  time {dt:.1f}s  train_loss={train_loss:.6f}  val_MAE={val_mae:.3f}  val_RMSE={val_rmse:.3f}")

        # save best
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            ckpt = os.path.join(save_dir, f"mscnn_best_epoch{epoch}_mae{val_mae:.3f}.pth")
            torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict()}, ckpt)
            print("Saved checkpoint:", ckpt)

    return model

# ---------- usage ----------
if __name__ == '__main__':
    pass
    # train_img_dir_A = r"D:\crowd_counts\Data\ShanghaiTech\part_A\train_data"
    # train_den_dir_A = r"D:\crowd_counts\Data\ShanghaiTech\part_A\train_data\density_maps"
    # val_img_dir_A = r"D:\crowd_counts\Data\ShanghaiTech\part_A\test_data"
    # val_den_dir_A = r"D:\crowd_counts\Data\ShanghaiTech\part_A\test_data\density_maps"
    
    # train_img_dir_B = r"D:\crowd_counts\Data\ShanghaiTech\part_B\train_data"
    # train_den_dir_B = r"D:\crowd_counts\Data\ShanghaiTech\part_B\train_data\density_maps"
    # val_img_dir_B = r"D:\crowd_counts\Data\ShanghaiTech\part_B\test_data"
    # val_den_dir_B = r"D:\crowd_counts\Data\ShanghaiTech\part_B\test_data\density_maps"

    # # Dictionary with hyperparameters
    # config = {
    #     'epochs' : 10,
    #     'lr' : 1e-4,
    #     'batch_size' : 16,
    #     'target_size' : (256,256)
    # }

    # model = train_pipeline(train_image_dir=train_img_dir_A, train_density_dir=train_den_dir_A,
    #                        val_image_dir=val_img_dir_A, val_density_dir=val_den_dir_A,
    #                        train_image_dir_B=train_img_dir_A, train_density_dir_B=train_den_dir_A,
    #                        val_image_dir_B=val_img_dir_A, val_density_dir_B=val_den_dir_A,
    #                        target_size=config['target_size'], downsample_factor=4, batch_size=config['batch_size'],
    #                        num_epochs=config['epochs'], lr=config['lr'], device=None, save_dir='./checkpoints', vis_dir='./visuals')