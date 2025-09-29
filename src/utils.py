def get_9_crop_coords(H, W, crop_scale=0.9):
    """
    Return list of (y0, x0, crop_h, crop_w) for 9 fixed crops:
    top/center/bottom x left/center/right. crop_size = scale * original.
    """
    ch = int(round(H * crop_scale))
    cw = int(round(W * crop_scale))
    # Y positions: top(0), center, bottom
    ys = [0, (H - ch) // 2, H - ch]
    # X positions: left(0), center, right
    xs = [0, (W - cw) // 2, W - cw]

    coords = []
    for y in ys:
        for x in xs:
            coords.append((y, x, ch, cw))
    return coords

def crop_patch(img, den, y0, x0, ch, cw):
    """
    img: torch tensor (3,H,W)
    den: torch tensor (1,H,W)
    returns cropped img (3,ch,cw), den (1,ch,cw)
    """
    # ensure integer indices and in-bounds slicing
    y1 = y0 + ch
    x1 = x0 + cw

    assert 0 <= y0 < img.shape[1] and y1 <= img.shape[1], "y coords Out of range"
    assert 0 <= x0 < img.shape[2] and x1 <= img.shape[2], "x coords Out of range"

    img_patch = img[:, y0:y1, x0:x1]
    den_patch = den[:, y0:y1, x0:x1]
    return img_patch, den_patch

# ---------- quick test helper ----------
def sanity_check(loader, model):
    imgs_b, dens_b = next(iter(loader))
    print("imgs_b.shape", imgs_b.shape)
    print("dens_b.shape", dens_b.shape)
    device = next(model.parameters()).device
    preds = model(imgs_b.to(device))
    print("preds.shape", preds.shape)
    print("a few GT sums:", dens_b.sum(dim=(2,3)).squeeze(1)[:4])
    print("a few pred sums:", preds.sum(dim=(2,3)).squeeze(1)[:4].detach().cpu())


if __name__ == '__main__':
    pass
    # from torch.utils.data import DataLoader
    # from dataset import Input_Data, collate_resize
    # from model import MSCNN
    # val_img_dir = r"D:\crowd_counts\Data\ShanghaiTech\part_A\test_data"
    # val_den_dir = r"D:\crowd_counts\Data\ShanghaiTech\part_A\test_data\density_maps"

    # init_model = MSCNN()
    # val_ds = Input_Data(val_img_dir, val_den_dir)
    # val_loader = DataLoader(val_ds, batch_size=4, shuffle=False,
    #                     collate_fn=lambda b: collate_resize(b, target_size=(256,256), downsample_factor=4))
    # init_sanity_check = sanity_check(val_loader, init_model)