import torch
from pathlib import Path
from PIL import Image

from model import get_model
from dataset import get_preprocessing_transform


def predict_image(image_path):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # Get project paths
    project_root = Path(__file__).resolve().parent.parent

    checkpoint_path = (
            project_root / "outputs" / "eyewear_classifier.pth"
    )

    image_path = Path(image_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    model = get_model().to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    preprocessing = get_preprocessing_transform()

    image = Image.open(image_path).convert("RGB")

    image_tensor = preprocessing(image)

    image_tensor = image_tensor.unsqueeze(0).to(device)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(
            probabilities, dim=1
        )

    predicted_class = class_names[predicted_index.item()]

    confidence_percentage = confidence.item() * 100

    print("\n========== PREDICTION RESULTS ==========")

    print(f"Image: {image_path.name}")
    print(f"Predicted Class: {predicted_class}")
    print(f"Confidence: {confidence_percentage:.2f}%")

    print("\n========== CLASS PROBABILITIES ==========")

    for index, class_name in enumerate(class_names):

        probability = probabilities[0, index].item() * 100

        print(f"{class_name}: {probability:.2f}%")


if __name__ == "__main__":

    while(True):



        image_path = input("Enter image path: ").strip().strip('"')
        print("\n\n")
        if image_path == "q" or image_path == "Q":
            break
        predict_image(image_path)
