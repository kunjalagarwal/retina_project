import os
import torch
import pandas as pd
import numpy as np
import torch.nn as nn
import torch.optim as optim

from torchvision import transforms
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from dataset import RetinopathyDataset
from model import get_model
from utils import set_seed

# =========================
# CONFIG
# =========================
DATA_PATH = "data/train.csv"
IMG_DIR = "data/train_images"
SAVE_PATH = "models"

BATCH_SIZE = 8
EPOCHS = 10

os.makedirs(SAVE_PATH, exist_ok=True)

# =========================
# SETUP
# =========================
set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# LOAD DATA
# =========================
data = pd.read_csv(DATA_PATH)

train_df, val_df = train_test_split(
    data,
    test_size=0.2,
    stratify=data['diagnosis'],
    random_state=42
)

# =========================
# TRANSFORMS
# =========================
train_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

# =========================
# DATASETS
# =========================
train_dataset = RetinopathyDataset(train_df, IMG_DIR, train_transform)
val_dataset = RetinopathyDataset(val_df, IMG_DIR, val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

# =========================
# MODEL
# =========================
model = get_model(device)

# =========================
# LOSS
# =========================
labels = train_df['diagnosis'].values
weights = compute_class_weight(
    class_weight='balanced',
    classes=np.array([0,1,2,3,4]),
    y=labels
)
weights = torch.tensor(weights, dtype=torch.float).to(device)

criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = optim.AdamW(model.parameters(), lr=1e-4)

# =========================
# TRAIN
# =========================
best_acc = 0

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # VALIDATION
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            preds = outputs.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = 100 * correct / total
    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}, Acc: {acc:.2f}%")

    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), f"{SAVE_PATH}/best_model.pth")
        print("✅ Best model saved!")