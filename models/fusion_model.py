import torch
import torch.nn as nn

class FusionModel(nn.Module):
    def __init__(self, resnet_model, vit_model, blip_model, num_classes=5):
        super(FusionModel, self).__init__()
        self.resnet = resnet_model
        self.vit = vit_model
        self.blip = blip_model
        
        # Freeze backbone parameters entirely
        for param in self.resnet.parameters():
            param.requires_grad = False
        for param in self.vit.parameters():
            param.requires_grad = False
        for param in self.blip.parameters():
            param.requires_grad = False
            
        # Fusion head definition (1536 dim string) -> 512 -> 256 -> 5 classes
        self.fusion_head = nn.Sequential(
            nn.Linear(1536, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        with torch.no_grad():
            _, f_resnet = self.resnet(x, return_features=True)
            _, f_vit = self.vit(x, return_features=True)
            _, f_blip = self.blip(x, return_features=True)
            
        device = f_resnet.device
        
        # Ensure all features exist on main compute device
        f_vit = f_vit.to(device)
        f_blip = f_blip.to(device)
        
        f_concat = torch.cat((f_resnet, f_vit, f_blip), dim=1)
        out = self.fusion_head(f_concat)
        return out
