import torch
from torch.utils.data import DataLoader
from src.data_loader import OculoDataset, transform
from src.model import OculoXAIModel
import os

# --- 1. SETUP PATHS ---
# Update this if your test images are in a different folder
CSV_PATH = "data/metadata/full_df.csv" # Or your specific test CSV
IMG_DIR = "data/raw/Training images"   # Update to your test image folder
MODEL_PATH = "models/oculo_resnet50_test.pth"

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 2. LOAD DATA
    dataset = OculoDataset(CSV_PATH, IMG_DIR, transform=transform)
    test_loader = DataLoader(dataset, batch_size=16, shuffle=False)

    # 3. LOAD MODEL
    model = OculoXAIModel(num_classes=1).to(device)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print(f"Loaded weights from {MODEL_PATH}")
    else:
        print("Error: No weights found. Run train.py first!")
        return

    model.eval()
    correct = 0
    total = 0

    # 4. EVALUATION LOOP
    print("Starting Evaluation...")
    with torch.no_grad():
        for images, metas, labels in test_loader:
            images, metas, labels = images.to(device), metas.to(device), labels.to(device).unsqueeze(1)
            
            outputs = model(images, metas)
            predictions = torch.sigmoid(outputs) > 0.5
            
            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"\n✅ Test Accuracy: {accuracy:.2f}%")

if __name__ == "__main__":
    evaluate()