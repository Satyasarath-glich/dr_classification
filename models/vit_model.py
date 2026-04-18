import torch
import torch.nn as nn
from transformers import ViTModel

class ViTDRModel(nn.Module):
    def __init__(self, num_classes=5):
        super(ViTDRModel, self).__init__()
        # Load google/vit-base-patch16-224 pretrained
        self.vit = ViTModel.from_pretrained('google/vit-base-patch16-224')
        
        # Extract features and reduce shape
        self.feature_extractor = nn.Sequential(
            nn.Linear(self.vit.config.hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        # Classify
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x, return_features=False):
        # x shape should be (B, C, 224, 224)
        outputs = self.vit(pixel_values=x)
        # Use cls_token representation
        features = outputs.last_hidden_state[:, 0, :]
        features = self.feature_extractor(features)
        out = self.classifier(features)
        
        if return_features:
            return out, features
        return out
