import torch
import torch.nn as nn
from torchvision import models

# Load pretrained resnet18
model = models.resnet18(weights="IMAGENET1K_V1")

# Replace last layer for binary classification (AI vs Real)
model.fc = nn.Linear(model.fc.in_features, 2)

# Save it as a dummy trained model (random weights, just for testing)
torch.save(model.state_dict(), "saved_model.pth")

print("✅ saved_model.pth created!")
