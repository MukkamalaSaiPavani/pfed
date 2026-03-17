# Drone Visual Localization using PFED + ALIKED + LightGlue

## Problem
Estimate drone location using satellite imagery in GPS-denied environments.

## Pipeline
Drone Image → PFED → Top-K Satellite Tiles → ALIKED → LightGlue → RANSAC → Homography → Location

## Models Used
- PFED (ResNet18 backbone)
- ALIKED (keypoint detection)
- LightGlue (feature matching)

## Training Details
- Triplet Loss
- Epochs: 10
- Batch Size: 16
- Embedding Size: 256

## Results
- Successful retrieval of correct satellite tiles
- Accurate localization using homography

## How to Run
```bash
python pipeline.py
