from PIL import Image
from torchvision.transforms import v2
from torch.utils.data import Dataset, DataLoader

class PersonDataset(Dataset):
    def __init__(self, img_dir, ids, split="train", transforms=None):
        self.img_dir = img_dir
        self.ids = ids
        self.split = split
        self.transforms = transforms

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        pid = self.ids[idx]
        stem = f"{self.img_dir}/{pid}_"
        img_path = f"{stem}img.png"
        mask_path = f"{stem}mask.png"
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.transforms is not None:
            image = self.transforms(image)
            mask = self.transforms(mask)

        return image, mask
