# Brain Tumor MRI Classification Using MobileNetV2

This project classifies brain MRI images into four classes:

- Glioma
- Meningioma
- Pituitary Tumor
- No Tumor

The project compares two MobileNetV2 transfer learning approaches:

1. MobileNetV2 with the pretrained base frozen
2. MobileNetV2 with selected later layers fine-tuned

The models will be evaluated using accuracy, precision, recall, F1-score, and confusion matrices.

## Dataset

Brain Tumor MRI Dataset by Masoud Nickparvar from Kaggle.

## Project Goal

The goal is to study how effectively MobileNetV2 can classify brain MRI images and whether fine-tuning selected layers improves classification performance compared with using MobileNetV2 only as a frozen feature extractor.