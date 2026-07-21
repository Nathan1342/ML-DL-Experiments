# Adding one more layer
# Result -> Tiny higher accuracy 96.74 -> 97.12

# Test_2 -> Increasing amount of epochs to 6
# Results -> Accuracy: 97.48 (highest ever!!)

# Test_3 -> Adding dropout(0.3)
# Result -> Accuracy: 97.16 slight drop)

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# 1. Load dataset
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

# Tworzy nam grupy danych, np. po 64 obrazki
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64)

# 2. Define model
model = nn.Sequential(
    nn.Flatten(), # zamienia macierze pikseli na wektory
    nn.Linear(28*28, 128),
    nn.ReLU(),
    nn.Linear(128, 128),
    nn.Dropout(0.2),
    nn.Linear(128, 10)
)

# 3. Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. Training loop
epochs = 6

for epoch in range(epochs):
    for images, labels in train_loader:

        predictions = model(images)

        loss = criterion(predictions, labels)

# PyTorch accumulates gradients by default.
# That means if you don't clear them, they keep adding up across batches.
        optimizer.zero_grad()

# we check here how each weight affected loss
        loss.backward()

# update of weights
        optimizer.step()

    print(f"Epoch {epoch+1} finished")

# 5. Evaluate accuracy
correct = 0
total = 0

# torcg.no_grad() -> Do not compute or store gradients for the operations inside this block.
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print("Test accuracy:", accuracy)

