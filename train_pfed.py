import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import torch.nn as nn
import torch.optim as optim

from pfed_model import PFEDModel
from triplet_dataset import TripletDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

dataset = TripletDataset(
    "./dataset/drone/drone",
    "./dataset/satellite/satellite",
    transform
)

loader = DataLoader(dataset, batch_size=16, shuffle=True)

model = PFEDModel().to(device)

criterion = nn.TripletMarginLoss(margin=1.0)

optimizer = optim.Adam(model.parameters(), lr=1e-4)

EPOCHS = 10

for epoch in range(EPOCHS):

    total_loss = 0

    for anchor, positive, negative in loader:

        anchor = anchor.to(device)
        positive = positive.to(device)
        negative = negative.to(device)

        emb_anchor = model(anchor)
        emb_pos = model(positive)
        emb_neg = model(negative)

        loss = criterion(emb_anchor, emb_pos, emb_neg)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} Loss:", total_loss/len(loader))

torch.save(model.state_dict(), "pfed_model.pth")