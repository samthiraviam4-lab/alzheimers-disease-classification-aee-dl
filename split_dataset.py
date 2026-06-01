import os
from sklearn.model_selection import train_test_split

DATASET = "dataset"
TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/val"
TEST_DIR = "dataset/test"

if not os.path.exists(TRAIN_DIR):
    print("📌 Creating train/val/test split...")

    classes = os.listdir(DATASET)
    for c in classes:
        if os.path.isdir(os.path.join(DATASET, c)):
            os.makedirs(f"{TRAIN_DIR}/{c}", exist_ok=True)
            os.makedirs(f"{VAL_DIR}/{c}", exist_ok=True)
            os.makedirs(f"{TEST_DIR}/{c}", exist_ok=True)

            imgs = os.listdir(f"{DATASET}/{c}")
            train, test = train_test_split(imgs, test_size=0.20, random_state=42)
            train, val = train_test_split(train, test_size=0.20, random_state=42)

            for i in train:
                os.rename(f"{DATASET}/{c}/{i}", f"{TRAIN_DIR}/{c}/{i}")

            for i in val:
                os.rename(f"{DATASET}/{c}/{i}", f"{VAL_DIR}/{c}/{i}")

            for i in test:
                os.rename(f"{DATASET}/{c}/{i}", f"{TEST_DIR}/{c}/{i}")

    print("✅ Dataset split completed!")
else:
    print("Dataset already split.")
