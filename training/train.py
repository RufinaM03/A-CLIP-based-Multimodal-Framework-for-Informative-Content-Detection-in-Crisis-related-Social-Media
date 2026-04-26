import torch
from torch.utils.data import DataLoader
from models.clip_model import CLIPClassifier
from data.dataset import CrisisDataset
from training.engine import train_one_epoch
from training.loss import clip_loss

def train(config):
    device = config["device"]

    dataset = CrisisDataset(
        config["csv_file"],
        config["image_dir"],
        config["tokenizer"]
    )

    dataloader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True)

    model = CLIPClassifier(device).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    loss_fn = clip_loss()

    for epoch in range(config["epochs"]):
        loss = train_one_epoch(model, dataloader, optimizer, loss_fn, device)
        print(f"Epoch {epoch}: Loss = {loss}")