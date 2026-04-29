import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import os
from torchvision import transforms

class OculoDataset(Dataset):
    def __init__(self, csv_path, img_dir, transform=None):
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.transform = transform
        
        # Mapping Sex to Numbers
        if 'Patient Sex' in self.df.columns:
            self.df['Patient Sex'] = self.df['Patient Sex'].map({'Male': 1, 'Female': 0})
        
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # 1. Load Image
        img_name = self.df.iloc[idx]['filename']
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert("RGB")

        # 2. Extract Metadata
        age = self.df.iloc[idx]['Patient Age'] / 100.0
        sex = self.df.iloc[idx]['Patient Sex']
        meta = torch.tensor([age, sex], dtype=torch.float32)

        # 3. Get Label and Convert Text to Number
        raw_label = self.df.iloc[idx]['target']
        
        # If label is text, convert it. 
        # (Example: 'Normal' -> 0, 'Abnormal' -> 1)
        # Adjust these names based on what is actually in your CSV
        if isinstance(raw_label, str):
            label_value = 1.0 if raw_label != 'N' else 0.0
        else:
            label_value = float(raw_label)
            
        label = torch.tensor(label_value, dtype=torch.float32)

        if self.transform:
            image = self.transform(image)

        return image, meta, label

# Standard Preprocessing for ResNet-50
transform = transforms.Compose([
    transforms.Resize((224, 224)),           # Resize to ResNet standard
    transforms.RandomHorizontalFlip(p=0.5),  # Augmentation: Flip 50% of images
    transforms.RandomRotation(degrees=15),   # Augmentation: Slight tilt
    transforms.ToTensor(),                   # Convert image to numbers (0 to 1)
    # The standard ImageNet normalization
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
])