# Two conv layer -> ~90% accuracy
# Test 1 -> add third conv layer (64 filters -> the same as second one)
# Result -> 1 percent point increase in accuracy
# Test 2 -> adding batch normalisation
# Result -> 0.5 percent point decerase but better matching in cm at 6x6
# Test 3 -> data augmentation -> adding few transformations
# Result -> lower accuracy, though i think better cm

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

transform = transforms.Compose([
    transforms.RandomGrayscale(p=0.1),
    transforms.RandomCrop(28, padding=4),
    transforms.RandomRotation(10),
    transforms.ToTensor(), # zamienia numpy array lub cokolwiek innego na pytorch tensor
    transforms.Normalize((0.5,), (0.5,)) # normalizuje na [-1, 1]
])

train_dataset = datasets.FashionMNIST(
    root="./data_fashion",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.FashionMNIST(
    root="./data_fashion",
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
# 2. Define model
model = nn.Sequential(
    nn.Conv2d(1, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(32, 64, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(64, 64, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.Flatten(),
    nn.Linear(64 * 7 * 7, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
).to(device)

# 3. Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. Training loop
epochs = 6

for epoch in range(epochs):
    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        predictions = model(images)
        loss = criterion(predictions, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1} finished")

# 5. Evaluate accuracy
correct = 0
total = 0
all_preds = []
all_labels = []

# torcg.no_grad() -> Do not compute or store gradients for the operations inside this block.
with torch.no_grad():
    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print("Test accuracy:", accuracy)

# Confusion Matrix normalised
cm = confusion_matrix(all_labels, all_preds, normalize="true")

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, cmap="Blues")

plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("FashionMnist Confusion Matrix")

plt.show()