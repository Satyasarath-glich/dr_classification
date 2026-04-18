import os
import torch
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report
from tqdm import tqdm

from dataset import get_dataloaders
from models.resnet_model import ResNet50Model
from models.vit_model import ViTDRModel
from models.blip_model import BLIP2DRModel
from models.fusion_model import FusionModel

def evaluate_model(model, test_loader, device, model_name, plot_dir):
    print(f"\nEvaluating {model_name}...")
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=f"Eval {model_name}"):
            images = images.to(device)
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
                    outputs = outputs[0]
            
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    # Metrics
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    prec = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    rec = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(5), yticklabels=range(5))
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix: {model_name}')
    plt.savefig(os.path.join(plot_dir, f'cm_{model_name}.png'))
    plt.close()
    
    creport = classification_report(all_labels, all_preds, digits=4)
    print(f"Classification Report for {model_name}:\n{creport}")
    
    return {
        "Model": model_name,
        "Accuracy": acc,
        "F1 Score (Weighted)": f1,
        "Precision (Weighted)": prec,
        "Recall (Weighted)": rec
    }

import argparse

def main():
    parser = argparse.ArgumentParser(description="Evaluate DR classification models")
    parser.add_argument('--model', type=str, default='all', choices=['resnet', 'vit', 'blip', 'fusion', 'all'],
                        help="Which model to evaluate individually")
    args = parser.parse_args()

    print("\n" + "=" * 50)
    print(f"🧪 STARTING EVALUATIONS FOR MODEL(S): {args.model.upper()}")
    print("=" * 50 + "\n")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    data_csv = "/content/train.csv"
    img_dir = "/content/train_images"
    save_dir = "/content/drive/MyDrive/DR_checkpoints"
    results_dir = "results"
    
    os.makedirs(results_dir, exist_ok=True)
    
    # Get test loaders with matching batch size
    _, _, test_loader_16 = get_dataloaders(data_csv, img_dir, batch_size=16)
    _, _, test_loader_32 = get_dataloaders(data_csv, img_dir, batch_size=32)
    _, _, test_loader_8 = get_dataloaders(data_csv, img_dir, batch_size=8)
    
    results = []
    
    # 1. ResNet50
    if args.model in ['resnet', 'all']:
        resnet = ResNet50Model().to(device)
        resnet_path = os.path.join(save_dir, "resnet_best.pth")
        if os.path.exists(resnet_path):
            resnet.load_state_dict(torch.load(resnet_path, map_location=device))
            res = evaluate_model(resnet, test_loader_32, device, "ResNet-50", results_dir)
            results.append(res)
        else:
            print(f"File not found: {resnet_path}")
        
    # 2. ViT
    if args.model in ['vit', 'all']:
        vit = ViTDRModel().to(device)
        vit_path = os.path.join(save_dir, "vit_best.pth")
        if os.path.exists(vit_path):
            vit.load_state_dict(torch.load(vit_path, map_location=device))
            res = evaluate_model(vit, test_loader_16, device, "ViT", results_dir)
            results.append(res)
        else:
            print(f"File not found: {vit_path}")
        
    # 3. BLIP-2
    if args.model in ['blip', 'all']:
        blip = BLIP2DRModel().to(device)
        blip_path = os.path.join(save_dir, "blip_best.pth")
        if os.path.exists(blip_path):
            blip.load_state_dict(torch.load(blip_path, map_location=device))
            res = evaluate_model(blip, test_loader_8, device, "BLIP-2", results_dir)
            results.append(res)
        else:
            print(f"File not found: {blip_path}")
        
    # 4. Fusion Model
    if args.model in ['fusion', 'all']:
        resnet_path = os.path.join(save_dir, "resnet_best.pth")
        vit_path = os.path.join(save_dir, "vit_best.pth")
        blip_path = os.path.join(save_dir, "blip_best.pth")
        if os.path.exists(resnet_path) and os.path.exists(vit_path) and os.path.exists(blip_path):
            resnet = ResNet50Model().to(device)
            resnet.load_state_dict(torch.load(resnet_path, map_location=device))
            vit = ViTDRModel().to(device)
            vit.load_state_dict(torch.load(vit_path, map_location=device))
            blip = BLIP2DRModel().to(device)
            blip.load_state_dict(torch.load(blip_path, map_location=device))

            fusion = FusionModel(resnet, vit, blip).to(device)
            fusion_path = os.path.join(save_dir, "fusion_best.pth")
            if os.path.exists(fusion_path):
                fusion.load_state_dict(torch.load(fusion_path, map_location=device))
                res = evaluate_model(fusion, test_loader_16, device, "Fusion Model", results_dir)
                results.append(res)
            else:
                print(f"File not found: {fusion_path}")
            
    if results:
        df_results = pd.DataFrame(results)
        
        # Append to existing csv instead of overwriting if running individually
        csv_path = os.path.join(results_dir, "metrics.csv")
        if os.path.exists(csv_path) and args.model != 'all':
            existing_df = pd.read_csv(csv_path)
            # Remove existing rows for models we just evaluated
            existing_df = existing_df[~existing_df['Model'].isin([r['Model'] for r in results])]
            df_results = pd.concat([existing_df, df_results], ignore_index=True)
            
        df_results.to_csv(csv_path, index=False)
        print("\nEvaluation Results Updated:")
        print(df_results)
    else:
        print("No models found to evaluate.")

if __name__ == "__main__":
    main()
