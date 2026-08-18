
import os
import numpy as np
from PIL import Image

from paddle.io import Dataset
import paddle.vision.transforms as T


class WheatRustSegDataset(Dataset):
    def __init__(self, dataset_root, list_path, image_size=224, is_train=True):
        super().__init__()

        self.dataset_root = dataset_root
        self.samples = []
        self.image_size = image_size

        with open(list_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                img_rel, mask_rel = line.split()
                img_path = os.path.join(dataset_root, img_rel)
                mask_path = os.path.join(dataset_root, mask_rel)

                self.samples.append((img_path, mask_path))

        self.img_transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = self.img_transform(image)

        mask = mask.resize((self.image_size, self.image_size), resample=Image.NEAREST)
        mask = np.array(mask).astype("int64")
        mask = (mask > 0).astype("int64")

        return image, mask

    def __len__(self):
        return len(self.samples)
