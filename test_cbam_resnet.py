import torch
import numpy as np
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
from PIL import Image
import matplotlib.pyplot as plt
import os
import torchvision.models as models
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================================
# CBAM + ResNet MODEL (added here)
# ======================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Linear(in_planes, in_planes // ratio)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(in_planes // ratio, in_planes)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.fc2(self.relu(self.fc1(self.avg_pool(x).view(b, c))))
        max_out = self.fc2(self.relu(self.fc1(self.max_pool(x).view(b, c))))
        out = avg_out + max_out
        return self.sigmoid(out).view(b, c, 1, 1)


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg, mx], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)


class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        out = x * self.ca(x)
        out = out * self.sa(out)
        return out


class CBAMResNet(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

        self.cbam3 = CBAM(1024)
        self.cbam4 = CBAM(2048)

        in_features = self.base.fc.in_features
        self.base.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        x = self.base.conv1(x)
        x = self.base.bn1(x)
        x = self.base.relu(x)
        x = self.base.maxpool(x)

        x = self.base.layer1(x)
        x = self.base.layer2(x)

        x = self.base.layer3(x)
        x = self.cbam3(x)

        x = self.base.layer4(x)
        x = self.cbam4(x)

        x = self.base.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.base.fc(x)
        return x


# ======================================
# YOUR ORIGINAL CODE (unchanged)
# ======================================

TEST_DIR = "dataset/test"
MODEL_PATH = "best_cbam_resnet1.pth"

# Load model
model = CBAMResNet(num_classes=4).to(device)
state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)
model.load_state_dict(state_dict, strict=False)
model.eval()

# class names
classes = sorted(os.listdir(TEST_DIR))

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# test loader
test_set = datasets.ImageFolder(TEST_DIR, transform=tf)
test_loader = DataLoader(test_set, batch_size=16, shuffle=False)

# =============================
# TEST ACCURACY + REPORT
# =============================
y_true, y_pred = [], []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs = imgs.to(device)
        outputs = model(imgs)
        _, predicted = outputs.max(1)

        y_true.extend(labels.numpy())
        y_pred.extend(predicted.cpu().numpy())

print("\n📊 Classification Report:")
print(classification_report(y_true, y_pred, target_names=classes))


# =============================
# SINGLE IMAGE PREDICTION
# =============================
def predict(img_path):
    img = Image.open(img_path).convert("RGB")
    img_tensor = tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)
        pred = torch.argmax(output, 1).item()

    plt.imshow(np.array(img))
    plt.title(f"Predicted: {classes[pred]}")
    plt.axis("off")
    plt.show()

# RUN PREDICTION ON md.jpg
predict("md.jpg")
