import os
import torch
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms
from sklearn.metrics.pairwise import cosine_similarity

from pfed_model import PFEDModel
from lightglue import LightGlue, ALIKED


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# Load PFED model
# -------------------------

pfed_model = PFEDModel()
pfed_model.load_state_dict(torch.load("pfed_model.pth", map_location=device))
pfed_model = pfed_model.to(device)
pfed_model.eval()

# -------------------------
# Image transform
# -------------------------

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# -------------------------
# Load satellite embeddings
# -------------------------

sat_dir = "./dataset/satellite/satellite"

sat_embeddings = []
sat_paths = []

print("Computing satellite embeddings...")

for root, _, files in os.walk(sat_dir):

    for f in files:

        if f.lower().endswith((".tif", ".jpg", ".png")):

            path = os.path.join(root, f)

            img = Image.open(path).convert("RGB")
            img = transform(img).unsqueeze(0).to(device)

            with torch.no_grad():
                emb = pfed_model(img)

            sat_embeddings.append(emb.cpu().numpy()[0])
            sat_paths.append(path)

sat_embeddings = np.array(sat_embeddings)

print("Satellite tiles:", len(sat_embeddings))

# -------------------------
# Select drone image
# -------------------------

drone_dir = "./dataset/drone/drone"

drone_img_path = None

for root, _, files in os.walk(drone_dir):
    for f in files:
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            drone_img_path = os.path.join(root, f)
            break
    if drone_img_path:
        break

print("Drone image:", drone_img_path)

# -------------------------
# Drone embedding
# -------------------------

drone_img = Image.open(drone_img_path).convert("RGB")
drone_tensor = transform(drone_img).unsqueeze(0).to(device)

with torch.no_grad():
    drone_embedding = pfed_model(drone_tensor).cpu().numpy()

# -------------------------
# Retrieval
# -------------------------

similarities = cosine_similarity(drone_embedding, sat_embeddings)[0]

top_k = 5

indices = np.argsort(similarities)[::-1][:top_k]

candidate_tiles = [sat_paths[i] for i in indices]

print("\nTop satellite candidates:")

for t in candidate_tiles:
    print(t)

# -------------------------
# Feature matching models
# -------------------------

extractor = ALIKED(max_num_keypoints=4096).eval().to(device)
matcher = LightGlue(features="aliked").eval().to(device)

best_matches = 0
best_location = None
best_tile = None

drone_tensor = transforms.Resize((512,512))(drone_img)
drone_tensor = transforms.ToTensor()(drone_tensor).unsqueeze(0).to(device)

# -------------------------
# Match each candidate tile
# -------------------------

for tile_path in candidate_tiles:

    sat_img = Image.open(tile_path).convert("RGB")

    sat_tensor = transforms.Resize((512,512))(sat_img)
    sat_tensor = transforms.ToTensor()(sat_tensor).unsqueeze(0).to(device)

    with torch.no_grad():

        feats_drone = extractor.extract(drone_tensor)
        feats_sat = extractor.extract(sat_tensor)

        matches = matcher({
            "image0": feats_drone,
            "image1": feats_sat
        })

    kpts0 = feats_drone["keypoints"][0].cpu().numpy()
    kpts1 = feats_sat["keypoints"][0].cpu().numpy()

    matches_idx = matches["matches"][0].cpu().numpy()

    valid = matches_idx > -1

    idx0 = np.where(valid)[0]
    idx1 = matches_idx[valid]

    idx1 = idx1[idx1 < len(kpts1)]
    idx0 = idx0[:len(idx1)]

    mkpts0 = kpts0[idx0]
    mkpts1 = kpts1[idx1]

    if len(mkpts0) < 4:
        continue

    H, mask = cv2.findHomography(mkpts0, mkpts1, cv2.RANSAC, 5.0)

    inliers = mask.ravel().astype(bool)

    mkpts0 = mkpts0[inliers]
    mkpts1 = mkpts1[inliers]

    print(tile_path, "matches:", len(mkpts0))

    if len(mkpts0) > best_matches:

        best_matches = len(mkpts0)
        best_tile = tile_path

        h, w = 512, 512
        center = np.array([[[w/2, h/2]]], dtype=np.float32)

        projected = cv2.perspectiveTransform(center, H)

        best_location = projected

# -------------------------
# Final result
# -------------------------

print("\nBest satellite tile:", best_tile)
print("Matches:", best_matches)
print("Estimated drone location:", best_location)
# -------------------------
# Visualize drone location
# -------------------------

sat_img = cv2.imread(best_tile)

x = int(best_location[0][0][0])
y = int(best_location[0][0][1])

# draw drone position
cv2.circle(sat_img, (x, y), 10, (0, 0, 255), -1)

cv2.putText(
    sat_img,
    "Drone Location",
    (x+15, y),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.6,
    (0,0,255),
    2
)

cv2.imwrite("drone_location.png", sat_img)

print("Drone location visualization saved as drone_location.png")