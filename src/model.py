import torch
import torch.nn as nn
from torchvision import models

class OculoXAIModel(nn.Module):
    def __init__(self, num_classes=1):
        super(OculoXAIModel, self).__init__()
        
        # 1. Image Branch (ResNet-50)
        self.resnet = models.resnet50(weights='IMAGENET1K_V1')
        # Remove the final fully connected layer
        self.num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity() 
        
        # 2. Metadata Branch (Age + Sex)
        self.meta_net = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU()
        )
        
        # 3. Fusion Layer
        # Joins the 2048 ResNet features + 16 Metadata features
        self.fusion_layer = nn.Sequential(
            nn.Linear(2048 + 16, 512), # 2048 (ResNet-50) + 16 (Metadata)
            nn.ReLU(),
            nn.Dropout(0.5),           # CRITICAL: This stops the 100% "fake" accuracy
            nn.Linear(512, 1)          # Binary output for Glaucoma/DR diagnosis
              )
    def forward(self, x, meta):
        # Extract image features
        img_features = self.resnet(x)
        
        # Extract metadata features
        meta_features = self.meta_net(meta)
        
        # Concatenate (Late Fusion)
        combined = torch.cat((img_features, meta_features), dim=1)
        
        # Final Classification
        logits = self.fusion_layer(combined)
        return logits