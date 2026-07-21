import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import numpy as np

# ----------------------
# 1. Dataset
# ----------------------

transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64)

# ----------------------
# 2. CNN Model
# ----------------------

class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        # 16 - ilość filtrów, 3 - wielkość filtra (3x3)
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(), # ReLU(x) = max(0, x)
            nn.MaxPool2d(2), # 2 - wielkość okna które przesuwa się po obrazie i wybiera maksimum cech

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


model = CNN()

# we take batch of images from data_loader
image, label = test_dataset[6]
# then we take just one out of them
image_batch = image.unsqueeze(0)

# we put this one image through first layer of out model
with torch.no_grad():
    feature_maps = model.conv_layers[0](image_batch)  # conv1
    x = model.conv_layers[1](feature_maps)  # ReLU
    x = model.conv_layers[2](x)
    feature_maps2 = model.conv_layers[3](x)  # conv2
    feature_maps2 = model.conv_layers[4](feature_maps2)  # ReLU
    feature_maps2 = model.conv_layers[5](feature_maps2)  # MaxPool2

feature_maps = feature_maps.squeeze(0)

fig, axes = plt.subplots(4, 4, figsize=(8,8))

for i, ax in enumerate(axes.flat):
    ax.imshow(feature_maps[i], cmap="gray")
    ax.axis("off")
    ax.set_title(f"Filter {i}")

plt.show()

feature_maps2 = feature_maps2.squeeze(0)  # remove batch dimension

fig, axes = plt.subplots(4, 8, figsize=(12,6))  # 32 maps
for i, ax in enumerate(axes.flat):
    ax.imshow(feature_maps2[i], cmap='gray')
    ax.axis('off')
    ax.set_title(f"F{i}")
plt.show()