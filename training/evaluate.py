import torch
from pathlib import Path
from dataset import get_dataloaders
from model import get_model, get_loss_function


def evaluate_model():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    train_loader, valid_loader, test_loader = get_dataloaders()

    project_root = Path(__file__).resolve().parent.parent
    checkpoint_path = project_root / "outputs" / "eyewear_classifier.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    if class_names != test_loader.dataset.classes:
        raise ValueError("Training and testing class order do not match.")

    model = get_model().to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    loss_function = get_loss_function(
        train_loader.dataset,
        device
    )

    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = loss_function(outputs, labels)

            predictions = torch.argmax(outputs, dim=1)

            running_loss += loss.item() * labels.size(0)

            correct_predictions += (
                    predictions == labels
            ).sum().item()

            total_predictions += labels.size(0)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    test_loss = running_loss / total_predictions

    test_accuracy = (
                            correct_predictions / total_predictions
                    ) * 100

    number_of_classes = len(class_names)

    confusion_matrix = torch.bincount(
        torch.tensor(all_labels) * number_of_classes
        + torch.tensor(all_predictions),
        minlength=number_of_classes ** 2
    ).reshape(number_of_classes, number_of_classes)

    print("\n========== TEST RESULTS ==========")

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.2f}%")

    print("\n========== CONFUSION MATRIX ==========")
    print("Rows = Actual classes")
    print("Columns = Predicted classes")

    print(" " * 20, end="")

    for name in class_names:
        print(f"{name:>20}", end="")

    print()

    for index, name in enumerate(class_names):

        print(f"{name:<20}", end="")

        for value in confusion_matrix[index]:
            print(f"{value.item():>20}", end="")

        print()

    # Calculate per-class metrics
    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        f"{'Class':<20}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1-score':>12}"
        f"{'Support':>12}"
    )

    for index, name in enumerate(class_names):

        true_positives = confusion_matrix[index, index].item()

        false_positives = (
                confusion_matrix[:, index].sum().item()
                - true_positives
        )

        false_negatives = (
                confusion_matrix[index, :].sum().item()
                - true_positives
        )

        support = confusion_matrix[index, :].sum().item()

        precision_denominator = true_positives + false_positives
        recall_denominator = true_positives + false_negatives

        precision = (
            true_positives / precision_denominator
            if precision_denominator > 0 else 0.0
        )

        recall = (
            true_positives / recall_denominator
            if recall_denominator > 0 else 0.0
        )

        f1_score = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0.0
        )

        print(
            f"{name:<20}"
            f"{precision:>12.4f}"
            f"{recall:>12.4f}"
            f"{f1_score:>12.4f}"
            f"{support:>12}"
        )


if __name__ == "__main__":
    evaluate_model()
