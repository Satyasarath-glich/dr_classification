import torch
import torch.nn as nn
import torchvision.models as models

class ResNet50Model(nn.Module):
    def __init__(self, num_classes=5):
        super(ResNet50Model, self).__init__()
        # Load pretrained ResNet-50
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        
        in_features = self.backbone.fc.in_features
        # Replace original classification head
        self.backbone.fc = nn.Identity() 
        
        # New Dense-512 Feature extractor and dropout
        self.feature_extractor = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Classifier
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x, return_features=False):
        features = self.backbone(x)
        features = self.feature_extractor(features)
        out = self.classifier(features)
        
        if return_features:
            return out, features
        return out
