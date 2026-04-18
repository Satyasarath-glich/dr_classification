import torch
import torch.nn as nn
from transformers import Blip2VisionModel

class BLIP2DRModel(nn.Module):
    def __init__(self, num_classes=5):
        super(BLIP2DRModel, self).__init__()
        # Load Salesforce/blip2-opt-2.7b vision mechanism
        # Using bitsandbytes for 8bit memory optimization
        self.blip_vision = Blip2VisionModel.from_pretrained(
            "Salesforce/blip2-opt-2.7b", 
            load_in_8bit=True, 
            device_map="auto"
        )
        
        hidden_size = self.blip_vision.config.hidden_size
        
        # Projection layer to Dense-512 based on instructions
        self.feature_extractor = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x, return_features=False):
        # We process without AMP for vision extraction if 8-bit quantization is active
        with torch.cuda.amp.autocast(enabled=False):
            # Casting input to match device & FP16 dtype for bitsandbytes models
            inputs = x.to(self.blip_vision.device, dtype=torch.float16)
            outputs = self.blip_vision(pixel_values=inputs)
            
        # Take global average pool over sequence outputs
        features = outputs.last_hidden_state.mean(dim=1).float()
        
        features = self.feature_extractor(features)
        out = self.classifier(features)
        
        if return_features:
            return out, features
        return out
