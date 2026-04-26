import torch
import torch.nn as nn
import clip  # or transformers CLIP

class CLIPClassifier(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.model, _ = clip.load("ViT-B/32", device=device)

    def forward(self, images, texts):
        image_features = self.model.encode_image(images)
        text_features = self.model.encode_text(texts)

        logits = image_features @ text_features.T
        return logits