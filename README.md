# RISE-MICCAI Code Sample

## Purpose
This anonymized MATLAB code sample is a shortened and cleaned version of a research pipeline used in preliminary breast tomosynthesis studies.

It is intended to demonstrate coding and experimental-design experience relevant to medical imaging AI rather than to distribute a clinical dataset or a fully reproducible research package.

## What the sample demonstrates
- Patient-wise stratified cross-validation
- Explicit prevention of patient leakage between training and test folds
- Fusion of image features with a clinical variable (age)
- Transfer learning using a ResNet-50 image branch
- Leakage-safe normalization of the clinical variable using training-fold statistics only
- Image-level and patient-level evaluation
- Reproducible random seed and centralized experiment configuration

## Data
No clinical data, patient identifiers, institutional information, or trained weights are included.

The sample expects:
- `data/images/<class_name>/*.tif`
- `data/clinical_features.xlsx`

The clinical table should contain:
- `PatientID`
- `Age`

The example assumes the patient identifier is the part of the image filename before the first underscore. This convention should be replaced by an explicit metadata join in a production pipeline.

## Notes
This code sample was refactored from a longer exploratory research script. Dataset-specific analysis, extended plots, Grad-CAM visualization, and additional patient-level aggregation strategies were intentionally omitted to keep the submission focused and readable.

The code is written in MATLAB and requires Deep Learning Toolbox and the ResNet-50 support package.
