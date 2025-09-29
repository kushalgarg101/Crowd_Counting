import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
import os
from PIL import Image
import numpy as np
from typing import Tuple

from utils import get_9_crop_coords, crop_patch

class Input_Data(Dataset):
    def __init__(self, image_dir: str, density_maps_dir: str):
        self.image_dir = image_dir
        self.density_maps_dir = density_maps_dir
        self.full_images_dir_path = os.path.join(self.image_dir, "images")
        self.image_files = os.listdir(self.full_images_dir_path)
        self.density_map_files = os.listdir(self.density_maps_dir)

        assert len(self.image_files) == len(self.density_map_files)

    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, index: int):
        assert index < len(self.image_files), "Index out of range"
        
        img_path = os.path.join(self.full_images_dir_path, self.image_files[index])
        img = Image.open(img_path).convert('RGB')

        # convert to tensor and normalize to [0,1]
        img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0 #[C,H,W]

        # Load density map
        den_map_path = os.path.join(self.density_maps_dir, self.density_map_files[index])
        den_map1 = np.load(den_map_path)
        # Convert density map to torch tensor
        den_map = torch.from_numpy(den_map1).unsqueeze(0).float() #[1,H,W]
        return img, den_map

class PatchAugmentedDataset(Dataset):
    """
    9 fixed crops per image, and optional horizontal flips => 18 samples per image.
    Index mapping:
      idx -> orig_i = idx // num_aug_per_image
             aug_id  = idx % num_aug_per_image
    where aug_id < 9 => original orientation, aug_id >= 9 => flipped.
    """
    def __init__(self, base_dataset: Input_Data, crop_scale: float =0.9, horizontal_flip: bool=True):
        assert crop_scale > 0 and crop_scale <= 1.0

        self.base = base_dataset
        self.crop_scale = crop_scale
        self.flip = horizontal_flip
        self.num_crops = 9
        self.num_aug = self.num_crops * (2 if self.flip else 1)

    def __len__(self):
        return len(self.base) * self.num_aug

    def __getitem__(self, idx: int):
        base_idx = idx // self.num_aug
        aug_id = idx % self.num_aug
        img, den = self.base[base_idx]
        # ensure inputs are torch tensors, shapes: img (3,H,W), den (1,H,W)
        if isinstance(img, (list, tuple)):
            img = img[0]
        # compute crop coords for this image size
        H = img.shape[1]
        W = img.shape[2]
        coords = get_9_crop_coords(H, W, crop_scale=self.crop_scale)
        crop_id = aug_id % self.num_crops
        y0, x0, ch, cw = coords[crop_id]
        img_patch, den_patch = crop_patch(img, den, y0, x0, ch, cw)

        flipped = False
        if self.flip and aug_id >= self.num_crops:
            img_patch = torch.flip(img_patch, dims=[2])   # horizontal flip
            den_patch = torch.flip(den_patch, dims=[2])
            flipped = True

        return img_patch, den_patch  # shapes: (3,ch,cw), (1,ch,cw)

# ---------- collate function ----------
def collate_resize(batch, target_size: Tuple[int,int]=(256,256), downsample_factor: int=4):
    """
    batch: list of (img_tensor, den_tensor)
      - img_tensor: (3, H, W), torch.Tensor float [0,1]
      - den_tensor: (1, H, W), torch.Tensor float
    returns:
      imgs_b: (B,3,H_t,W_t), dens_b: (B,1,H_out,W_out)
    """
    H_t, W_t = target_size
    f = downsample_factor
    assert H_t % f == 0 and W_t % f == 0, "target_size must be divisible by downsample_factor"

    imgs_resized = []
    dens_down = []

    for img, den in batch:
        # ensure float tensors and correct shapes
        if isinstance(img, np.ndarray):
            img = torch.from_numpy(img).permute(2,0,1).float() / 255.0
        if isinstance(den, np.ndarray):
            den = torch.from_numpy(den).unsqueeze(0).float()

        img = img.float()
        den = den.float()

        img_b = img.unsqueeze(0)   # (1,3,H,W)
        den_b = den.unsqueeze(0)   # (1,1,H,W)

        # resize image and density to target_size
        img_res = F.interpolate(img_b, size=(H_t, W_t), mode='bilinear', align_corners=False)
        den_res = F.interpolate(den_b, size=(H_t, W_t), mode='bilinear', align_corners=False)

        # preserve original total count
        orig_sum = den.sum().item()
        new_sum = den_res.sum().item()
        if new_sum > 0 and orig_sum > 0:
            den_res = den_res * (orig_sum / new_sum)

        # downsample density by sum-pooling to model output size
        if f > 1:
            den_downsampled = F.avg_pool2d(den_res, kernel_size=f, stride=f) * (f * f)
        else:
            den_downsampled = den_res

        imgs_resized.append(img_res.squeeze(0))
        dens_down.append(den_downsampled.squeeze(0))

    imgs_b = torch.stack(imgs_resized, dim=0)
    dens_b = torch.stack(dens_down, dim=0)
    return imgs_b, dens_b


if __name__ == "__main__":
    pass
    # import torch
    # from torch.utils.data import Dataset, ConcatDataset, DataLoader
    # import torch.nn.functional as F
    # import os
    # from PIL import Image
    # import numpy as np
    # from typing import Tuple
    # from utils import *
    # image_dir_A = r"D:\crowd_counts\Data\ShanghaiTech\part_A\train_data"
    # density_maps_dir_A = r"D:\crowd_counts\Data\ShanghaiTech\part_A\train_data\density_maps"
    # image_dir_B = r"D:\crowd_counts\Data\ShanghaiTech\part_B\train_data"
    # density_maps_dir_B = r"D:\crowd_counts\Data\ShanghaiTech\part_B\train_data\density_maps"

    # ds_a = Input_Data(image_dir_A, density_maps_dir_A)
    # ds_b = Input_Data(image_dir_B, density_maps_dir_B)

    # aug_a = PatchAugmentedDataset(ds_a, crop_scale=0.9, horizontal_flip=True)
    # aug_b = PatchAugmentedDataset(ds_b, crop_scale=0.9, horizontal_flip=True)

    # # concat both augmented datasets
    # combined = ConcatDataset([aug_a, aug_b])

    # collate_train = lambda batch: collate_resize(batch,
    #     target_size=(256, 256), downsample_factor=4)

    # train_loader = DataLoader(combined, batch_size=2, shuffle=True, collate_fn=collate_train)
    # for img, den in train_loader:
    #     print(img, den)
    #     break