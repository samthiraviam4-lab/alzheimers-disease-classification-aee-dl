import torch
import torch.nn.functional as F
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt

# =========================
# IMPORT YOUR MODEL
# =========================
from cbam_resnet import CBAMResNet

# =========================
# DEVICE
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =========================
# LOAD TRAINED MODEL
# =========================
model = CBAMResNet(num_classes=4).to(device)
model.load_state_dict(
    torch.load("best_cbam_resnet1.pth", map_location=device)
)
model.eval()
print("✅ Model loaded successfully")

# =========================
# FIND LAST CONV LAYER
# =========================
def find_last_conv_layer(model):
    last_conv = None
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            last_conv = module
    return last_conv

target_layer = find_last_conv_layer(model)

if target_layer is None:
    raise RuntimeError("❌ No convolution layer found!")

print("✅ Target layer for Grad-CAM:", target_layer)

# =========================
# GRAD-CAM CLASS
# =========================
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def generate(self, input_tensor, class_idx=None):
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = torch.argmax(output, dim=1)

        self.model.zero_grad()
        output[0, class_idx].backward()

        # Global average pooling of gradients
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)

        # Weighted sum of activations
        cam = torch.sum(weights * self.activations, dim=1)

        cam = F.relu(cam)
        cam = cam.squeeze().detach().cpu().numpy()

        # Normalize
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam

# =========================
# IMAGE PREPROCESSING
# =========================
def load_mri_image(path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    img = Image.open(path).convert("RGB")
    img_tensor = transform(img)
    return img_tensor.unsqueeze(0)

# 🔴 CHANGE IMAGE PATH HERE
image_path = r"C:/Users/samth/OneDrive/Documents/ALziemer_final_project/md.jpg"

input_image = load_mri_image(image_path).to(device)

# =========================
# MODEL PREDICTION
# =========================
with torch.no_grad():
    output = model(input_image)
    predicted_class = torch.argmax(output, dim=1).item()

print("🧠 Predicted class index:", predicted_class)

# =========================
# APPLY GRAD-CAM
# =========================
gradcam = GradCAM(model, target_layer)
cam = gradcam.generate(input_image, class_idx=predicted_class)

# =========================
# LOAD ORIGINAL IMAGE
# =========================
original = cv2.imread(image_path)
original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

cam_resized = cv2.resize(cam, (original.shape[1], original.shape[0]))

# =========================
# CREATE HEATMAP
# =========================
heatmap = np.uint8(255 * cam_resized)

# Threshold to get high-importance region
_, thresh = cv2.threshold(heatmap, 150, 255, cv2.THRESH_BINARY)

# Find contours
contours, _ = cv2.findContours(
    thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

circled_image = original.copy()

if len(contours) > 0:
    largest_contour = max(contours, key=cv2.contourArea)
    (x, y), radius = cv2.minEnclosingCircle(largest_contour)
    center = (int(x), int(y))
    radius = int(radius)

    # Draw circle
    cv2.circle(circled_image, center, radius, (255, 0, 0), 3)

# =========================
# DISPLAY RESULTS
# =========================
plt.figure(figsize=(6, 6))
plt.imshow(original)
plt.imshow(cam_resized, cmap="jet", alpha=0.4)
plt.title("Grad-CAM Explanation")
plt.axis("off")
plt.show()

plt.figure(figsize=(6, 6))
plt.imshow(circled_image)
plt.title("Grad-CAM with Disease Region Highlighted")
plt.axis("off")
plt.show()