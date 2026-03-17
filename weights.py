import torch

weights = torch.load("pfed_model.pth")

print(weights.keys())