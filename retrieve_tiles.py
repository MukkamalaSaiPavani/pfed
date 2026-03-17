import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from sklearn.metrics.pairwise import cosine_similarity

from pfed_model import PFEDModel

# -------------------------
# Device
# -------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# Load trained PFED model
# -------------------------

model = PFEDModel()
model.load_state_dict(torch.load("pfed_model.pth", map_location=device))
model = model.to(device)
model.eval()

# -------------------------
# Image transform
# -------------------------

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# -------------------------
# Satellite dataset path
# -------------------------

sat_dir = "./dataset/satellite/satellite"

sat_embeddings = []
sat_paths = []

# -------------------------
# Compute satellite embeddings
# -------------------------

print("Computing satellite embeddings...")

for root, _, files in os.walk(sat_dir):

    for f in files:

        if f.lower().endswith((".tif", ".jpg", ".png")):

            path = os.path.join(root, f)

            img = Image.open(path).convert("RGB")
            img = transform(img).unsqueeze(0).to(device)

            with torch.no_grad():
                emb = model(img)

            sat_embeddings.append(emb.cpu().numpy()[0])
            sat_paths.append(path)

sat_embeddings = np.array(sat_embeddings)

print("Total satellite tiles:", len(sat_embeddings))

# -------------------------
# Drone image input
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

print("Using drone image:", drone_img_path)

drone_img = Image.open(drone_img_path).convert("RGB")
drone_img = transform(drone_img).unsqueeze(0).to(device)

with torch.no_grad():
    drone_embedding = model(drone_img).cpu().numpy()

# -------------------------
# Similarity search
# -------------------------

similarities = cosine_similarity(drone_embedding, sat_embeddings)[0]

top_k = 5

indices = np.argsort(similarities)[::-1][:top_k]

print("\nTop matching satellite tiles:")

for i in indices:

    print(sat_paths[i], " similarity:", similarities[i])