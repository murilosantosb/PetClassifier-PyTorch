import argparse

import torch
from PIL import Image

from dataset import eval_transform
from model import PetClassifierCNN


def predict(image_path, checkpoint_path="data/processed/model.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    classes = checkpoint["classes"]

    model = PetClassifierCNN(num_classes=len(classes)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    image = Image.open(image_path).convert("RGB")
    tensor = eval_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0)
    predicted_class = classes[probs.argmax().item()]

    print(f"Predicted: {predicted_class} ({probs.max().item():.2%})")
    return predicted_class


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=str)
    parser.add_argument("--checkpoint", type=str, default="data/processed/model.pt")
    args = parser.parse_args()

    predict(args.image, checkpoint_path=args.checkpoint)
