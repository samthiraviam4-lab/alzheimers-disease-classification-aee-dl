import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from cbam_resnet import CBAMResNet
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os

# ======== CONFIG ========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_dir = "dataset"  # same folder as training
model_path = "best_cbam_resnet.pth"

# ======== LOAD MODEL ========
model = CBAMResNet(num_classes=4).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()
print("✅ Model loaded successfully!")

# ======== CLASS NAMES ========
classes = sorted(os.listdir(data_dir))
print(f"Classes: {classes}")

# ======== TEST ONE IMAGE ========
def predict_single_image(img_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    image = Image.open(img_path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs, 1)
        pred_class = classes[predicted.item()]

    # Show image + prediction
    plt.imshow(np.array(image))
    plt.title(f"Predicted: {pred_class}")
    plt.axis("off")
    plt.show()

# ======== EXAMPLE USAGE ========
# pick any image from your dataset
example_image = os.path.join(data_dir, "Mild Dementia", os.listdir(os.path.join(data_dir, "Mild Dementia"))[0])
print(f"Testing on: {example_image}")
predict_single_image(example_image)
# ======== EVALUATE TEST SET ========
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

test_data = datasets.ImageFolder(root=data_dir, transform=transform)
test_loader = DataLoader(test_data, batch_size=16, shuffle=False)

y_true, y_pred = [], []
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        _, predicted = outputs.max(1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(predicted.cpu().numpy())

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=classes))
