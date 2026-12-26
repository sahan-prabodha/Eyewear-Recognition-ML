# Eyewear Recognition ML

An offline machine learning project for eyewear classification, developed as a supporting component of **DriveSafe – AI-Powered Driver Safety and Companion System**.

## Project Overview

This project aims to develop a lightweight image classification model capable of identifying eyewear conditions from grayscale eye-region images.

The trained model will support DriveSafe's driver monitoring system by determining whether the driver's eyes can be reliably monitored.

## Classification Categories

The model will classify input images into three categories:

| Class | Description |
|---|---|
| `NORMAL` | Eyes visible without glasses. |
| `REGULAR_GLASSES` | Ordinary transparent prescription glasses. |
| `SUNGLASSES` | Dark or tinted glasses that prevent reliable eye monitoring. |

## Technology Stack

- **Programming Language:** Python
- **Deep Learning Framework:** PyTorch
- **Computer Vision Library:** Torchvision
- **Model Architecture:** MobileNetV3-Small
- **Learning Approach:** Transfer Learning
- **Image Format:** Grayscale
- **Input Image Dimensions:** 224 × 96 pixels

## Dataset

The dataset was collected from four Roboflow datasets and prepared for three-class image classification.

### Dataset Preparation Summary

- Original image files audited: 30,371
- Original images identified after grouping augmented copies: 10,148
- Final prepared eye-region images: 3,083
- Duplicate and near-duplicate images were investigated and removed.
- Face detection and eye-region extraction were performed using MediaPipe Face Landmarker.
- Extracted eye regions were resized to 224 × 96 pixels and converted to grayscale.
- Dataset splits were created at the original-image level.

### Dataset Distribution

| Class | Training | Validation | Testing | Total |
|---|---:|---:|---:|---:|
| NORMAL | 186 | 40 | 40 | 266 |
| REGULAR_GLASSES | 600 | 129 | 128 | 857 |
| SUNGLASSES | 1,372 | 294 | 294 | 1,960 |
| **Total** | **2,158** | **463** | **462** | **3,083** |

The dataset is excluded from this repository because of its size. Dataset sources, licences and preparation details will be documented separately.

## Project Structure

```text
Eyewear-Recognition-ML/
│
├── dataset/
│   └── prepared/
│       ├── train/
│       ├── valid/
│       └── test/
│
├── training/
│
├── outputs/
│
├── .venv/
├── .gitignore
└── README.md
```

## Hardware Considerations

The model is being developed with CPU-based training and inference in mind.

Development hardware:

- **Processor:** Intel Core i3-1315U (13th Generation)
- **Memory:** 8 GB RAM
- **Graphics:** Intel Integrated Graphics

## Future Integration

The trained eyewear classification model will be integrated into **DriveSafe – A Driver Monitoring and Companion Application** as part of its driver monitoring pipeline.

It will work alongside facial landmark detection and eye visibility assessment to help determine whether the driver's eyes can be reliably monitored.