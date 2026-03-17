import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from lightglue import LightGlue, ALIKED
import matplotlib.pyplot as plt
import numpy as np


# -------------------------
# Dataset Class
# -------------------------

class DroneSatelliteDataset(Dataset):

    def __init__(self, drone_dir, sat_dir, transform=None):

        self.drone_dir = drone_dir
        self.sat_dir = sat_dir
        self.transform = transform
        self.image_pairs = []

        folders = sorted(os.listdir(drone_dir))

        for folder in folders:

            drone_folder = os.path.join(drone_dir, folder)
            sat_folder = os.path.join(sat_dir, folder)

            if not os.path.isdir(drone_folder):
                continue

            for img in os.listdir(drone_folder):

                if img.lower().endswith(".jpg"):

                    base = img.split(".")[0]

                    drone_path = os.path.join(drone_folder, img)
                    sat_path = os.path.join(sat_folder, base + ".tif")

                    if os.path.exists(sat_path):

                        self.image_pairs.append((drone_path, sat_path))


    def __len__(self):
        return len(self.image_pairs)


    def __getitem__(self, idx):

        drone_path, sat_path = self.image_pairs[idx]

        drone_img = Image.open(drone_path).convert("RGB")
        sat_img = Image.open(sat_path).convert("RGB")

        if self.transform:
            drone_img = self.transform(drone_img)
            sat_img = self.transform(sat_img)

        return {
            "drone": drone_img,
            "satellite": sat_img
        }


# -------------------------
# Transform
# -------------------------

transform = transforms.Compose([
    transforms.Resize((512,512)),
    transforms.ToTensor()
])


# -------------------------
# Dataset Paths
# -------------------------

drone_path = "./dataset/drone/drone"
sat_path = "./dataset/satellite/satellite"


dataset = DroneSatelliteDataset(drone_path, sat_path, transform)

loader = DataLoader(dataset, batch_size=1, shuffle=True)

print("Total image pairs:", len(dataset))


for batch in loader:
    print("Drone image shape:", batch["drone"].shape)
    print("Satellite image shape:", batch["satellite"].shape)
    break


# -------------------------
# Device
# -------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------
# Load Models
# -------------------------

extractor = ALIKED(max_num_keypoints=4096).eval().to(device)
matcher = LightGlue(features="aliked").eval().to(device)


# -------------------------
# Get Sample Batch
# -------------------------

batch = next(iter(loader))

drone_img = batch["drone"].to(device)
sat_img = batch["satellite"].to(device)


# -------------------------
# Feature Extraction
# -------------------------

with torch.no_grad():

    feats_drone = extractor.extract(drone_img)
    feats_sat = extractor.extract(sat_img)

    matches = matcher({
        "image0": feats_drone,
        "image1": feats_sat
    })

print("Feature matching completed")


# -------------------------
# Extract Keypoints
# -------------------------

kpts0 = feats_drone["keypoints"][0].cpu().numpy()
kpts1 = feats_sat["keypoints"][0].cpu().numpy()

matches_idx = matches["matches"][0].cpu().numpy()


# -------------------------
# Safe Match Filtering
# -------------------------

valid = matches_idx > -1

idx0 = np.where(valid)[0]
idx1 = matches_idx[valid]

# prevent out-of-bound indices
idx1 = idx1[idx1 < len(kpts1)]
idx0 = idx0[:len(idx1)]

mkpts0 = kpts0[idx0]
mkpts1 = kpts1[idx1]
import cv2

if len(mkpts0) >= 4:
    H, mask = cv2.findHomography(
        mkpts0,
        mkpts1,
        cv2.RANSAC,
        5.0
    )

    inliers = mask.ravel().astype(bool)

    mkpts0 = mkpts0[inliers]
    mkpts1 = mkpts1[inliers]

    print("Matches after RANSAC:", len(mkpts0))

else:
    print("Not enough matches for homography")



# -------------------------
# Convert Images
# -------------------------

drone_img_np = drone_img[0].permute(1,2,0).cpu().numpy()
sat_img_np = sat_img[0].permute(1,2,0).cpu().numpy()

drone_img_np = (drone_img_np * 255).astype(np.uint8)
sat_img_np = (sat_img_np * 255).astype(np.uint8)
h, w = drone_img_np.shape[:2]

center = np.array([[[w/2, h/2]]], dtype=np.float32)

projected = cv2.perspectiveTransform(center, H)

print("Estimated drone location on satellite image:", projected)


# -------------------------
# Combine Images
# -------------------------

combined = np.hstack((drone_img_np, sat_img_np))


# -------------------------
# Plot Matches
# -------------------------

plt.figure(figsize=(12,6))
plt.imshow(combined)

for i in range(len(mkpts0)):

    x0, y0 = mkpts0[i]
    x1, y1 = mkpts1[i]

    plt.plot(
        [x0, x1 + drone_img_np.shape[1]],
        [y0, y1],
        'r-', linewidth=0.5
    )

plt.axis("off")

plt.savefig("matches.png", dpi=300, bbox_inches="tight")

print("Match visualization saved as matches.png")