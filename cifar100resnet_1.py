# Full training -> 69 acc
# Partial Training -> 68 acc, lower loss though
# Full freeze Training -> 54 acc, the weakest
# Each training done with 5 epochs cuz its like a motherfucker

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

def set_train_mode(model, mode="full"):
    if mode == "full":
        # wszystko się uczy
        for param in model.parameters():
            param.requires_grad = True

    elif mode == "partial":
        # zamrażamy early layers
        for name, param in model.named_parameters():
            if "layer3" in name or "layer4" in name or "fc" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

    elif mode == "fc_only":
        # uczymy tylko classifier
        for param in model.parameters():
            param.requires_grad = False

        for param in model.fc.parameters():
            param.requires_grad = True

    else:
        raise ValueError("mode must be: full / partial / fc_only")


transform_train = transforms.Compose([
    transforms.Resize(224),  # ważne dla ResNet
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(224, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

transform_test = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

trainset = torchvision.datasets.CIFAR100(
    root='./data', train=True, download=True, transform=transform_train)

trainloader = torch.utils.data.DataLoader(
    trainset, batch_size=64, shuffle=True, num_workers=0)

testset = torchvision.datasets.CIFAR100(
    root='./data', train=False, download=True, transform=transform_test)

testloader = torch.utils.data.DataLoader(
    testset, batch_size=64, shuffle=False, num_workers=0)

import torchvision.models as models

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# zmiana ostatniej warstwy
model.fc = nn.Linear(model.fc.in_features, 100)

set_train_mode(model, mode="fc_only")

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.001)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

for epoch in range(5):
    running_loss = 0.0

    for inputs, labels in trainloader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {running_loss:.3f}")

correct = 0
total = 0
all_preds = []
all_labels = []

# torcg.no_grad() -> Do not compute or store gradients for the operations inside this block.
with torch.no_grad():
    for images, labels in testloader:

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
plt.title("Cifar100 Confusion Matrix")

plt.show()