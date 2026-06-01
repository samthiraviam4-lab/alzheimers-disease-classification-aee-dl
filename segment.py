import torch
import torch.nn.functional as F
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import os

# 🔥 Import the EXACT model used in training
from cbam_resnet import CBAMResNet

# =========================
# DEVICE
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# LOAD TRAINED MODEL
# =========================
MODEL_PATH = "best_cbam_resnet1.pth"

model = CBAMResNet(num_classes=4).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

print("Model loaded successfully")

# =========================
# CLASS NAMES
# =========================
TEST_DIR = "dataset/test"
classes = sorted(os.listdir(TEST_DIR))

# =========================
# IMAGE TRANSFORM
# =========================
tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# =========================
# TARGET LAYER FOR GRAD-CAM
# =========================
target_layer = model.base.layer4[-1].conv3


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

    def generate(self, input_tensor, class_idx):
        output = self.model(input_tensor)

        self.model.zero_grad()
        output[0, class_idx].backward()

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1)

        cam = F.relu(cam)
        cam = cam.squeeze().detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam


# =========================
# PREDICT + SEGMENT FUNCTION
# =========================
def predict_with_segmentation(img_path):

    img = Image.open(img_path).convert("RGB")
    img_tensor = tf(img).unsqueeze(0).to(device)

    # Prediction
    with torch.no_grad():
        output = model(img_tensor)
        pred = torch.argmax(output, 1).item()

    print("Predicted Stage:", classes[pred])

    # Generate Grad-CAM
    gradcam = GradCAM(model, target_layer)
    cam = gradcam.generate(img_tensor, pred)

    # Load original image
    original = cv2.imread(img_path)
    original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

    cam_resized = cv2.resize(cam, (original.shape[1], original.shape[0]))

    # Create heatmap
    heatmap = np.uint8(255 * cam_resized)

    # Threshold for strongest region
    _, binary_mask = cv2.threshold(heatmap, 170, 255, cv2.THRESH_BINARY)

    # Clean noise
    kernel = np.ones((5, 5), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    # Find contours
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Create overlay image
    overlay = original.copy()

    # Apply heatmap overlay
    overlay = cv2.addWeighted(
        overlay,
        0.6,
        cv2.applyColorMap(heatmap, cv2.COLORMAP_JET),
        0.4,
        0
    )

    # Draw circle on strongest region
    if len(contours) > 0:
        largest_contour = max(contours, key=cv2.contourArea)
        (x, y), radius = cv2.minEnclosingCircle(largest_contour)
        center = (int(x), int(y))
        radius = int(radius)

        cv2.circle(overlay, center, radius, (255, 0, 0), 3)

    # Show single combined image
    plt.figure(figsize=(6,6))
    plt.imshow(overlay)
    plt.title(f"XAI (Grad-CAM + Localization)\nPredicted: {classes[pred]}")
    plt.axis("off")
    plt.show()


# =========================
# RUN
# =========================
predict_with_segmentation("md4.jpg")