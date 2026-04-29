import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.data_loader import OculoDataset, transform
from src.model import OculoXAIModel
import os

# --- 1. SETUP PATHS ---
CSV_PATH = "data/metadata/full_df.csv"
IMG_DIR = "data/raw/Training images" 
MODEL_SAVE_PATH = "models/oculo_resnet50_test.pth"

os.makedirs("models", exist_ok=True)

def train():
    # --- 2. PREPARE DATA ---
    print("Loading dataset...")
    try:
        dataset = OculoDataset(CSV_PATH, IMG_DIR, transform=transform)
        train_loader = DataLoader(dataset, batch_size=16, shuffle=True)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # --- 3. INITIALIZE MODEL ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OculoXAIModel(num_classes=1).to(device)

    # --- 4. FREEZE RESNET BACKBONE ---
    for param in model.resnet.parameters():
        param.requires_grad = False

    # --- 5. LOSS & OPTIMIZER (RECTIFIED) ---
    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0001,
        weight_decay=1e-4
    ) 

    # --- 6. TRAINING LOOP (FIXED INDENTATION) ---
    print(f"Starting training session on {device}...")
    model.train()

    epochs = 1 
    for epoch in range(epochs): 
        running_loss = 0.0
        for i, (images, metas, labels) in enumerate(train_loader):
            # Standard PyTorch Training Step
            images, metas, labels = images.to(device), metas.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images, metas)
            loss = criterion(outputs, labels.unsqueeze(1).float())
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            if (i + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")
        
        # Save Checkpoint
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"Epoch {epoch+1} Complete. Checkpoint saved: {MODEL_SAVE_PATH}")

    # --- 7. SAVE THE WEIGHTS ---
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"\n✅ Success! New weights saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train()