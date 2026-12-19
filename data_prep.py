import json, os
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

ROOT = "/content/data/Bangunan Retak"
SPLIT_PATH = os.path.join(ROOT, "split.json")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
SEED = 42

# class_to_idx: Cracked = 0, Non Cracked = 1
CLASS_WEIGHTS = [1.687, 0.711]

class CrackDataset(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        rel, y = self.items[i]
        img = Image.open(os.path.join(ROOT, rel)).convert("RGB")
        return self.tf(img), y

def get_transforms(img_size=128, grayscale=False, augment=True):
    base = [transforms.Resize((img_size, img_size))]
    aug = [
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
    ] if augment else []
    if grayscale:
        gray = [transforms.Grayscale(num_output_channels=1)]
        norm = transforms.Normalize([0.5], [0.5])
    else:
        gray = []
        norm = transforms.Normalize(MEAN, STD)
    train_tf = transforms.Compose(base + aug + gray + [transforms.ToTensor(), norm])
    eval_tf = transforms.Compose(base + gray + [transforms.ToTensor(), norm])
    return train_tf, eval_tf

def get_loaders(batch_size=32, img_size=128, grayscale=False, augment=True, num_workers=2):
    with open(SPLIT_PATH) as f:
        s = json.load(f)
    train_tf, eval_tf = get_transforms(img_size, grayscale, augment)
    g = torch.Generator().manual_seed(SEED)
    train = DataLoader(CrackDataset(s["train"], train_tf), batch_size, shuffle=True,
                       num_workers=num_workers, generator=g)
    val = DataLoader(CrackDataset(s["val"], eval_tf), batch_size, num_workers=num_workers)
    test = DataLoader(CrackDataset(s["test"], eval_tf), batch_size, num_workers=num_workers)
    return train, val, test, s["class_to_idx"]
