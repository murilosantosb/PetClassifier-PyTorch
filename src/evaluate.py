import argparse

import torch

from dataset import get_loaders
from model import PetClassifierCNN


def evaluate(checkpoint_path="data/processed/model.pt", batch_size=32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader, _ = get_loaders(batch_size=batch_size)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = PetClassifierCNN(num_classes=len(checkpoint["classes"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total
    print(f"Test accuracy: {accuracy:.4f} ({correct}/{total})")
    return accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="data/processed/model.pt")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    evaluate(checkpoint_path=args.checkpoint, batch_size=args.batch_size)
