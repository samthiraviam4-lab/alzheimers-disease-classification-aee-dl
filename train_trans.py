import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from cbam_resnet import CBAMResNetWithTransformer  # <-- import the hybrid model
import os
import warnings
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import ReduceLROnPlateau

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
warnings.filterwarnings("ignore")

# ==========================
# CONFIG
# ==========================
device = torch.device("cpu")  # keep CPU to avoid GPU memory issues

DATASET   = "dataset"              # folder containing 4 classes (initial full dataset)
TRAIN_DIR = "dataset/train"
VAL_DIR   = "dataset/val"
TEST_DIR  = "dataset/test"

BATCH  = 8
EPOCHS = 1
LR     = 1e-4
MODEL_PATH = "best_cbam_resnet_transformer.pth"


def main():
    print("🚀 Training Started...")

    # ==========================
    # AUTO SPLIT DATASET
    # ==========================

    if not os.path.exists(TRAIN_DIR):
        print("📌 Creating train/val/test split...")

        classes = os.listdir(DATASET)
        for c in classes:
            class_path = os.path.join(DATASET, c)
            # skip existing split folders if they are already there
            if c in ["train", "val", "test"]:
                continue

            os.makedirs(f"{TRAIN_DIR}/{c}", exist_ok=True)
            os.makedirs(f"{VAL_DIR}/{c}", exist_ok=True)
            os.makedirs(f"{TEST_DIR}/{c}", exist_ok=True)

            imgs = os.listdir(class_path)
            train, test = train_test_split(imgs, test_size=0.20, random_state=42)
            train, val  = train_test_split(train, test_size=0.20, random_state=42)

            for i in train:
                os.rename(f"{DATASET}/{c}/{i}", f"{TRAIN_DIR}/{c}/{i}")

            for i in val:
                os.rename(f"{DATASET}/{c}/{i}", f"{VAL_DIR}/{c}/{i}")

            for i in test:
                os.rename(f"{DATASET}/{c}/{i}", f"{TEST_DIR}/{c}/{i}")

        print("✅ Dataset split completed!")

    # ==========================
    # DATA LOADERS
    # ==========================

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    train_set = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
    val_set   = datasets.ImageFolder(VAL_DIR, transform=test_tf)

    train_loader = DataLoader(train_set, batch_size=BATCH, shuffle=True)
    val_loader   = DataLoader(val_set, batch_size=BATCH, shuffle=False)

    print(f"🧾 Train samples: {len(train_set)}, Val samples: {len(val_set)}")

    # ==========================
    # MODEL
    # ==========================
    model = CBAMResNetWithTransformer(num_classes=4).to(device)
    print("✅ Model created on", device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    # ==========================
    # TRAINING LOOP
    # ==========================
    best_val_loss = float("inf")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        correct = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()

        train_acc = correct / len(train_set)

        # ===== Validation =====
        model.eval()
        val_loss = 0.0
        correct = 0

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                val_loss += criterion(outputs, labels).item()
                correct += (outputs.argmax(1) == labels).sum().item()

        val_acc = correct / len(val_set)

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Val Loss: {val_loss:.4f}"
        )

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_PATH)
            print("💾 Model saved!")

    print("🎉 Training Finished!")


if __name__ == "__main__":
    print("✅ train_trans.py started")
    main()
