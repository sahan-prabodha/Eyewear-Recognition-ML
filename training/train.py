
import torch
from dataset import get_dataloaders
from model import (
    get_model,
    freeze_feature_extractor,
    unfreeze_last_feature_layers,
    get_loss_function,
    get_optimizer
)
from pathlib import Path
import copy

def train_one_epoch(model, train_loader, loss_function, optimizer, device):

    model.train()

    for layer in model.features:
        if not any(parameter.requires_grad for parameter in layer.parameters()):
            layer.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * labels.size(0)

        predictions = torch.argmax(outputs, dim=1)

        correct_predictions += (predictions == labels).sum().item()
        total_predictions += labels.size(0)

    epoch_loss = running_loss / total_predictions

    epoch_accuracy = (
                             correct_predictions / total_predictions
                     ) * 100

    return epoch_loss, epoch_accuracy



def validate_one_epoch(model, valid_loader, loss_function, device):

    model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0

    with torch.no_grad():

        for images, labels in valid_loader:

            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = loss_function(outputs, labels)
            running_loss += loss.item() * labels.size(0)

            predictions = torch.argmax(outputs, dim=1)

            correct_predictions += (predictions == labels).sum().item()
            total_predictions += labels.size(0)

    epoch_loss = running_loss / total_predictions

    epoch_accuracy = (
                             correct_predictions / total_predictions
                     ) * 100

    return epoch_loss, epoch_accuracy

def train_model():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    train_loader, valid_loader, test_loader = get_dataloaders()

    model = get_model().to(device)

    loss_function = get_loss_function(
        train_loader.dataset,
        device
    )

    freeze_feature_extractor(model)

    optimizer = get_optimizer(model, phase=1)

    best_valid_loss = float("inf")
    best_model_weights = copy.deepcopy(model.state_dict())
    best_phase = 1
    best_epoch = 0

    for epoch in range(10):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            loss_function,
            optimizer,
            device
        )

        valid_loss, valid_accuracy = validate_one_epoch(
            model,
            valid_loader,
            loss_function,
            device
        )

        print(f"\nPhase 1 - Epoch [{epoch + 1}/10]")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {train_accuracy:.2f}%")
        print(f"Validation Loss: {valid_loss:.4f}")
        print(f"Validation Accuracy: {valid_accuracy:.2f}%")

        if valid_loss < best_valid_loss:

            best_valid_loss = valid_loss
            best_model_weights = copy.deepcopy(model.state_dict())
            best_phase = 1
            best_epoch = epoch + 1

            print("New best model found!")


    print("\nStarting Phase 2: Fine-tuning")

    unfreeze_last_feature_layers(model, num_layers=3)
    optimizer = get_optimizer(model, phase=2)

    for epoch in range(5):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            loss_function,
            optimizer,
            device
        )

        valid_loss, valid_accuracy = validate_one_epoch(
            model,
            valid_loader,
            loss_function,
            device
        )

        print(f"\nPhase 2 - Epoch [{epoch + 1}/5]")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {train_accuracy:.2f}%")
        print(f"Validation Loss: {valid_loss:.4f}")
        print(f"Validation Accuracy: {valid_accuracy:.2f}%")

        if valid_loss < best_valid_loss:

            best_valid_loss = valid_loss
            best_model_weights = copy.deepcopy(model.state_dict())
            best_phase = 2
            best_epoch = epoch + 1

            print("New best model found!")


    if best_valid_loss == float("inf"):
        raise RuntimeError("Training did not produce a valid checkpoint.")

    model.load_state_dict(best_model_weights)

    project_root = Path(__file__).resolve().parent.parent
    output_directory = project_root / "outputs"
    output_directory.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_directory / "eyewear_classifier.pth"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": train_loader.dataset.classes,
            "best_valid_loss": best_valid_loss,
            "best_phase": best_phase,
            "best_epoch": best_epoch
        },
        checkpoint_path
    )
    if checkpoint_path.exists():
        print("Checkpoint successfully saved!")

    print("\nTraining completed!")
    print(f"Best validation loss: {best_valid_loss:.4f}")
    print(f"Best model: Phase {best_phase}, Epoch {best_epoch}")
    print(f"Model saved to: {checkpoint_path}")


if __name__ == "__main__":
    train_model()