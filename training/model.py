from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
import torch.nn as nn
import torch


def get_model():
    weights = MobileNet_V3_Small_Weights.DEFAULT

    model = mobilenet_v3_small(weights=weights)

    model.classifier[3] = nn.Linear(
        in_features=1024,
        out_features=3
    )

    return model

def freeze_feature_extractor(model):

    # Freeze all feature extraction layers
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    # Keep the classifier trainable
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def unfreeze_last_feature_layers(model, num_layers=3):

    for parameter in model.features.parameters():
        parameter.requires_grad = False

    for layer in model.features[-num_layers:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True

    for parameter in model.classifier.parameters():
        parameter.requires_grad = True



def get_loss_function(train_dataset, device="cpu"):

    targets = torch.tensor(train_dataset.targets)

    class_counts = torch.bincount(
        targets,
        minlength=len(train_dataset.classes)
    )

    total_images = len(targets)
    number_of_classes = len(train_dataset.classes)

    class_weights = total_images / (
            number_of_classes * class_counts.float()
    )

    loss_function = nn.CrossEntropyLoss(
        weight=class_weights.to(device)
    )

    return loss_function



def get_optimizer(model, phase=1):

    if phase == 1:

        learning_rate = 0.001

    elif phase == 2:

        learning_rate = 0.0001

    else:

        raise ValueError("Phase must be either 1 or 2")

    # Only optimize parameters that are trainable
    optimizer = torch.optim.Adam(
        filter(
            lambda parameter: parameter.requires_grad,
            model.parameters()
        ),
        lr=learning_rate
    )

    return optimizer
