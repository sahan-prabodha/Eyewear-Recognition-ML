
from torchvision import transforms, datasets
from pathlib import Path
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "dataset" / "prepared"


def get_preprocessing_transform():

    preprocessing = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return preprocessing


def get_training_transform():
    # Random changes, used for training only. They imitate head movement,
    # imperfect cropping and lighting changes.
    return transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=8, translate=(0.08, 0.10), scale=(0.85, 1.15)),
        transforms.RandomPerspective(distortion_scale=0.25, p=0.5),
        transforms.ColorJitter(brightness=0.25, contrast=0.25),
        get_preprocessing_transform()
    ])


def get_dataloaders(batch_size=16):

    preprocessing = get_preprocessing_transform()

    train_dataset = datasets.ImageFolder(
        DATASET_PATH / "train",
        transform=get_training_transform()
    )

    valid_dataset = datasets.ImageFolder(
        DATASET_PATH / "valid",
        transform=preprocessing
    )

    test_dataset = datasets.ImageFolder(
        DATASET_PATH / "test",
        transform=preprocessing
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, valid_loader, test_loader
