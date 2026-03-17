import torch
import torch.nn as nn
import torchvision.models as models

class PFEDModel(nn.Module):

    def __init__(self, embedding_dim=256):
        super().__init__()

        backbone = models.resnet18(pretrained=True)

        self.features = nn.Sequential(*list(backbone.children())[:-1])

        self.fc = nn.Linear(512, embedding_dim)

    def forward(self, x):

        x = self.features(x)

        x = x.view(x.size(0), -1)

        x = self.fc(x)

        x = torch.nn.functional.normalize(x, p=2, dim=1)

        return x