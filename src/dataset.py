import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

IMAGE_SIZE = 224
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])


def get_loaders(data_dir="data/raw", batch_size=32, val_split=0.15, seed=42):
    train_dir = f"{data_dir}/training_set/training_set"
    test_dir = f"{data_dir}/test_set/test_set"

    train_full = datasets.ImageFolder(train_dir, transform=train_transform)
    val_full = datasets.ImageFolder(train_dir, transform=eval_transform)

    val_size = int(len(train_full) * val_split)
    train_size = len(train_full) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(
        range(len(train_full)), [train_size, val_size], generator=generator
    )

    train_dataset = Subset(train_full, train_subset.indices)
    val_dataset = Subset(val_full, val_subset.indices)
    test_dataset = datasets.ImageFolder(test_dir, transform=eval_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, train_full.classes
