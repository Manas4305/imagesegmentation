
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as T
import matplotlib.pyplot as plt
import numpy as np
import os
from PIL import Image

from load import VOCDataset
from transforms import SegmentationTransform

# Set paths
val_image_dir = r"C:\Users\drbdp\Downloads\VOC_filtered\val\images"
val_mask_dir = r"C:\Users\drbdp\Downloads\VOC_filtered\val\semantic_masks"
model_path = r"C:\Users\drbdp\Downloads\deeplabmodel\model\deeplabv3_voc2.pth"

# VOC color palette for 21 classes
VOC_COLORS = np.array([
    [0, 0, 0],        [128, 0, 0],      [0, 128, 0],      [128, 128, 0],
    [0, 0, 128],      [128, 0, 128],    [0, 128, 128],    [128, 128, 128],
    [64, 0, 0],       [192, 0, 0],      [64, 128, 0],     [192, 128, 0],
    [64, 0, 128],     [192, 0, 128],    [64, 128, 128],   [192, 128, 128],
    [0, 64, 0],       [128, 64, 0],     [0, 192, 0],      [128, 192, 0],
    [0, 64, 128]
], dtype=np.uint8)

def decode_segmap(mask):
    """Convert class indices to color mask."""
    color_mask = VOC_COLORS[mask]
    return color_mask

def pixel_accuracy(preds, labels):
    preds = torch.argmax(preds, dim=1)
    mask = labels != -1
    correct = (preds[mask] == labels[mask]).sum().item()
    total = mask.sum().item()
    return correct / total if total > 0 else 0

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
from torchvision.models.segmentation import deeplabv3_resnet50
model = deeplabv3_resnet50(pretrained=False, num_classes=21)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# Dataloader
val_transform = SegmentationTransform(resize=(256, 256))
val_dataset = VOCDataset(val_image_dir, val_mask_dir, transform=val_transform)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

# Run inference
total_acc = 0
save_dir = "test_predictions"
os.makedirs(save_dir, exist_ok=True)

with torch.no_grad():
    for i, (images, masks) in enumerate(val_loader):
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)['out']
        acc = pixel_accuracy(outputs, masks)
        total_acc += acc

        preds = torch.argmax(outputs, dim=1).squeeze(0).cpu().numpy()
        mask_decoded = decode_segmap(preds)

        # Save prediction
        out_img = Image.fromarray(mask_decoded.astype(np.uint8))
        out_img.save(os.path.join(save_dir, f"pred_{i}.png"))

        if i < 5:  # Show first 5 samples
            plt.figure(figsize=(10, 4))
            plt.subplot(1, 3, 1)
            plt.imshow(images[0].permute(1, 2, 0).cpu())
            plt.title("Input Image")
            plt.axis("off")

            plt.subplot(1, 3, 2)
            plt.imshow(decode_segmap(masks[0].cpu().numpy()))
            plt.title("Ground Truth")
            plt.axis("off")

            plt.subplot(1, 3, 3)
            plt.imshow(mask_decoded)
            plt.title("Prediction")
            plt.axis("off")

            plt.tight_layout()
            plt.show()

# Final Accuracy
avg_acc = total_acc / len(val_loader)
print(f"\nValidation Pixel Accuracy: {avg_acc:.4f}")
