
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models.segmentation import deeplabv3_resnet50
import matplotlib.pyplot as plt
import os

from load import VOCDataset
from transforms import SegmentationTransform

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Paths
train_image_dir = r"C:\Users\drbdp\Downloads\VOC_filtered\train\images"
train_mask_dir = r"C:\Users\drbdp\Downloads\VOC_filtered\train\semantic_masks"
val_image_dir = r"C:\Users\drbdp\Downloads\VOC_filtered\val\images"
val_mask_dir = r"C:\Users\drbdp\Downloads\VOC_filtered\val\semantic_masks"

# Transforms
train_transform = SegmentationTransform(resize=(256, 256))
val_transform = SegmentationTransform(resize=(256, 256))

# Datasets and Dataloaders
train_dataset = VOCDataset(train_image_dir, train_mask_dir, transform=train_transform)
val_dataset = VOCDataset(val_image_dir, val_mask_dir, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

# Model
model = deeplabv3_resnet50(pretrained=False, num_classes=21)
model = model.to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss(ignore_index=-1)
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Tracking for plots
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

# Accuracy function
def pixel_accuracy(preds, labels):
    preds = torch.argmax(preds, dim=1)
    mask = labels != -1
    correct = (preds[mask] == labels[mask]).sum().item()
    total = mask.sum().item()
    return correct / total if total > 0 else 0

# Training loop
epochs = 10
for epoch in range(epochs):
    model.train()
    total_train_loss = 0
    total_train_acc = 0

    for images, masks in train_loader:
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)['out']
        loss = criterion(outputs, masks)
        acc = pixel_accuracy(outputs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_train_loss += loss.item()
        total_train_acc += acc

    avg_train_loss = total_train_loss / len(train_loader)
    avg_train_acc = total_train_acc / len(train_loader)
    train_losses.append(avg_train_loss)
    train_accuracies.append(avg_train_acc)

    # Validation
    model.eval()
    total_val_loss = 0
    total_val_acc = 0

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)['out']
            loss = criterion(outputs, masks)
            acc = pixel_accuracy(outputs, masks)

            total_val_loss += loss.item()
            total_val_acc += acc

    avg_val_loss = total_val_loss / len(val_loader)
    avg_val_acc = total_val_acc / len(val_loader)
    val_losses.append(avg_val_loss)
    val_accuracies.append(avg_val_acc)

    print(f"\nEpoch [{epoch+1}/{epochs}]")
    print(f"Train Loss: {avg_train_loss:.4f}, Train Acc: {avg_train_acc:.4f}")
    print(f"Val   Loss: {avg_val_loss:.4f}, Val   Acc: {avg_val_acc:.4f}")

# Save model
model_save_path = "deeplabv3_voc.pth"
torch.save(model.state_dict(), model_save_path)
print(f"\nModel saved to {model_save_path}")

# Plot curves
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.title("Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label="Train Accuracy")
plt.plot(val_accuracies, label="Val Accuracy")
plt.title("Pixel Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()
plt.savefig("training_curves.png")
plt.show()
