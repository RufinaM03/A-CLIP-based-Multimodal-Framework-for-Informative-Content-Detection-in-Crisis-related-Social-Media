import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd

class CrisisDataset(Dataset):
    def __init__(self, csv_file, image_dir, tokenizer, transform=None):
        self.data = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.transform = transform
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        image_path = f"{self.image_dir}/{row['image']}"
        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        text = row['text']
        text_tokens = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True)

        label = row['label']

        return image, text_tokens, label