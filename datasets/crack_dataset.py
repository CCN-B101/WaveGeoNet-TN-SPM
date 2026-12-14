import random
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance
from scipy.ndimage import distance_transform_edt
import torch
from torch.utils.data import Dataset

sys.path.append(str(Path(__file__).resolve().parents[1]))
from configs.paths import DATASETS

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


class CrackGeoDataset(Dataset):
    """统一读取 4 个数据集，含多尺度随机裁剪抗过拟合、掩码二值化清洗与在线 EDT"""
    def __init__(self, dataset_name: str, split: str = "train", img_size: int = 448, augment: bool = False, scale_crop: bool = True):
        self.root = DATASETS[dataset_name] / split
        self.img_size = img_size
        self.augment = augment
        self.scale_crop = scale_crop

        sub_dirs = {p.name.lower(): p for p in self.root.iterdir() if p.is_dir()}
        img_dir = next(sub_dirs[k] for k in ["images", "image", "imgs", "img"] if k in sub_dirs)
        msk_dir = next(sub_dirs[k] for k in ["masks", "mask", "labels", "label", "gt"] if k in sub_dirs)

        imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
        msks = {p.stem: p for p in msk_dir.iterdir() if p.suffix.lower() in IMG_EXTS}

        self.pairs = []
        for im in imgs:
            mp = msks.get(im.stem) or msks.get(im.stem + "_mask")
            if mp is not None:
                self.pairs.append((im, mp))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, msk_path = self.pairs[idx]
        img = Image.open(img_path).convert("RGB")
        msk = Image.open(msk_path).convert("L")

        # 训练期多尺度随机裁剪（先在原图比例裁剪再缩放，有效防止 DeepCrack 小样本过拟合）
        if self.augment and self.scale_crop and random.random() < 0.7:
            w, h = img.size
            scale = random.uniform(0.75, 1.0)
            cw, ch = max(int(w * scale), 32), max(int(h * scale), 32)
            x0 = random.randint(0, w - cw)
            y0 = random.randint(0, h - ch)
            img = img.crop((x0, y0, x0 + cw, y0 + ch))
            msk = msk.crop((x0, y0, x0 + cw, y0 + ch))

        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        msk = msk.resize((self.img_size, self.img_size), Image.NEAREST)

        if self.augment:
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                msk = msk.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                msk = msk.transpose(Image.FLIP_TOP_BOTTOM)
            k = random.randint(0, 3)
            if k > 0:
                img = img.rotate(90 * k)
                msk = msk.rotate(90 * k)
            if random.random() < 0.5:
                img = ImageEnhance.Brightness(img).enhance(random.uniform(0.8, 1.2))
                img = ImageEnhance.Contrast(img).enhance(random.uniform(0.8, 1.2))

        img_np = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        img_np = (img_np - MEAN) / STD

        msk_bin = (np.asarray(msk, dtype=np.uint8) >= 128).astype(np.float32)
        dist_gt = distance_transform_edt(msk_bin > 0.5).astype(np.float32)

        return (
            torch.from_numpy(np.ascontiguousarray(img_np)),
            torch.from_numpy(np.ascontiguousarray(msk_bin)).unsqueeze(0),
            torch.from_numpy(np.ascontiguousarray(dist_gt)).unsqueeze(0),
        )
