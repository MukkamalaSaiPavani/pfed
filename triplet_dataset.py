import os
import random
from PIL import Image
from torch.utils.data import Dataset


class TripletDataset(Dataset):

    def __init__(self, drone_dir, sat_dir, transform=None):

        self.drone_dir = drone_dir
        self.sat_dir = sat_dir
        self.transform = transform

        self.triplets = []

        # Scan drone images
        for root, _, files in os.walk(drone_dir):

            for f in files:

                if f.lower().endswith((".jpg", ".jpeg", ".png")):

                    drone_path = os.path.join(root, f)

                    folder = os.path.basename(root)
                    base = f.split(".")[0]

                    pos_path = os.path.join(sat_dir, folder, base + ".tif")

                    # Skip if matching satellite tile doesn't exist
                    if not os.path.exists(pos_path):
                        continue

                    self.triplets.append((drone_path, pos_path))

        print("Valid drone-satellite pairs found:", len(self.triplets))


    def __len__(self):
        return len(self.triplets)


    def __getitem__(self, idx):

        drone_path, pos_path = self.triplets[idx]

        # Load anchor and positive
        anchor = Image.open(drone_path).convert("RGB")
        positive = Image.open(pos_path).convert("RGB")

        # Random negative sample
        while True:

            neg_folder = random.choice(os.listdir(self.sat_dir))
            neg_folder_path = os.path.join(self.sat_dir, neg_folder)

            if not os.path.isdir(neg_folder_path):
                continue

            neg_img = random.choice(os.listdir(neg_folder_path))

            if neg_img.lower().endswith((".tif", ".jpg", ".png")):

                neg_path = os.path.join(neg_folder_path, neg_img)

                # Avoid selecting the positive tile as negative
                if neg_path != pos_path:
                    break

        negative = Image.open(neg_path).convert("RGB")

        if self.transform:
            anchor = self.transform(anchor)
            positive = self.transform(positive)
            negative = self.transform(negative)

        return anchor, positive, negative