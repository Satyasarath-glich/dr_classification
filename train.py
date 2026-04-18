import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from dataset import get_dataloaders
from models.resnet_model import ResNet50Model
from models.vit_model import ViTDRModel
from models.blip_model import BLIP2DRModel
from models.fusion_model import FusionModel

def train_model(model, train_loader, val_loader, epochs, lr, save_path, device, model_name):
    print(f"\n--- Training {model_name} ---")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler()
    
    best_val_acc = 0.0
    patience = 7
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        
        # Train Loop
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast():
                try:
                    outputs = model(images)
                except RuntimeError as e:
                    if 'out of memory' in str(e):
                        print("OOM during forward pass, skipping batch.")
                        torch.cuda.empty_cache()
                        continue
                    else:
                        raise e
                    
                if isinstance(outputs, tuple):
                    outputs = outputs[0]  # Just use predictions, skip features
                
                loss = criterion(outputs, labels)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
        scheduler.step()
        
        train_loss /= len(train_loader.dataset)
        train_acc = 100. * train_correct / train_total
        
        # Validation Loop
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                images, labels = images.to(device), labels.to(device)
                with torch.cuda.amp.autocast():
                    outputs = model(images)
                    if isinstance(outputs, tuple):
                        outputs = outputs[0]
                    loss = criterion(outputs, labels)
                    
                val_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
        val_loss /= len(val_loader.dataset)
        val_acc = 100. * val_correct / val_total
        
        print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"-> Saved better model to {save_path}!")
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break
            
    print(f"Finished training {model_name}. Best Val Acc: {best_val_acc:.2f}%")
    # Load back the best state for downstream utilization
    model.load_state_dict(torch.load(save_path))
    return model

import argparse

def main():
    parser = argparse.ArgumentParser(description="Train DR classification models")
    parser.add_argument('--model', type=str, default='all', choices=['resnet', 'vit', 'blip', 'fusion', 'all'],
                        help="Which model to train individually")
    args = parser.parse_args()

    print("\n" + "=" * 50)
    print(f"🚀 STARTING TRAINING EXECUTIONS FOR MODEL(S): {args.model.upper()}")
    print("=" * 50 + "\n")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    data_csv = "/content/train.csv"
    img_dir = "/content/train_images"
    save_dir = "/content/drive/MyDrive/DR_checkpoints"
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Train ResNet50
    if args.model in ['resnet', 'all']:
        resnet_loader_t, resnet_loader_v, _ = get_dataloaders(data_csv, img_dir, batch_size=32)
        resnet = ResNet50Model().to(device)
        resnet_path = os.path.join(save_dir, "resnet_best.pth")
        resnet = train_model(resnet, resnet_loader_t, resnet_loader_v, epochs=30, lr=1e-4, 
                             save_path=resnet_path, device=device, model_name="ResNet-50")
    
    # 2. Train ViT
    if args.model in ['vit', 'all']:
        vit_loader_t, vit_loader_v, _ = get_dataloaders(data_csv, img_dir, batch_size=16)
        vit = ViTDRModel().to(device)
        vit_path = os.path.join(save_dir, "vit_best.pth")
        vit = train_model(vit, vit_loader_t, vit_loader_v, epochs=25, lr=2e-5, 
                          save_path=vit_path, device=device, model_name="ViT")
    
    # 3. Train BLIP-2
    if args.model in ['blip', 'all']:
        blip_loader_t, blip_loader_v, _ = get_dataloaders(data_csv, img_dir, batch_size=8)
        blip = BLIP2DRModel().to(device)
        blip_path = os.path.join(save_dir, "blip_best.pth")
        blip = train_model(blip, blip_loader_t, blip_loader_v, epochs=15, lr=1e-5, 
                           save_path=blip_path, device=device, model_name="BLIP-2")
    
    # 4. Train Fusion Model
    if args.model in ['fusion', 'all']:
        fusion_loader_t, fusion_loader_v, _ = get_dataloaders(data_csv, img_dir, batch_size=16)
        
        # Load pre-trained base models if they exist to form the FusionModel correctly
        print("Loading base models for fusion...")
        resnet = ResNet50Model().to(device)
        resnet_path = os.path.join(save_dir, "resnet_best.pth")
        if os.path.exists(resnet_path): resnet.load_state_dict(torch.load(resnet_path, map_location=device))
            
        vit = ViTDRModel().to(device)
        vit_path = os.path.join(save_dir, "vit_best.pth")
        if os.path.exists(vit_path): vit.load_state_dict(torch.load(vit_path, map_location=device))
            
        blip = BLIP2DRModel().to(device)
        blip_path = os.path.join(save_dir, "blip_best.pth")
        if os.path.exists(blip_path): blip.load_state_dict(torch.load(blip_path, map_location=device))
            
        fusion = FusionModel(resnet, vit, blip).to(device)
        fusion_path = os.path.join(save_dir, "fusion_best.pth")
        fusion = train_model(fusion, fusion_loader_t, fusion_loader_v, epochs=20, lr=5e-5, 
                             save_path=fusion_path, device=device, model_name="Fusion Model")

if __name__ == "__main__":
    main()
