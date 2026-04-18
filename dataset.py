import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
from PIL import Image

def remove_black_borders(img):
    """
    Remove black borders from retinal images using contour detection.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        img = img[y:y+h, x:x+w]
    return img

def apply_circular_crop(img):
    """
    Crop the image circularly.
    """
    h, w, _ = img.shape
    center = (w // 2, h // 2)
    radius = min(center[0], center[1], w-center[0], h-center[1])
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, center, radius, (255, 255, 255), -1)
    result = cv2.bitwise_and(img, img, mask=mask)
    return result

def apply_clahe(img):
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    final = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    return final

class APTOSDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row['id_code']
        label = row['diagnosis']
        
        img_path = os.path.join(self.img_dir, f"{img_id}.png")
        if not os.path.exists(img_path):
            img_path = os.path.join(self.img_dir, f"{img_id}.jpg") # fallback
            
        img = cv2.imread(img_path)
        if img is None:
            # Handle edge case if image does not exist
            raise FileNotFoundError(f"Image not found: {img_path}")
            
        # Domain-specific Preprocessing
        img = remove_black_borders(img)
        img = apply_circular_crop(img)
        img = apply_clahe(img)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        pil_img = Image.fromarray(img)
        
        if self.transform:
            pil_img = self.transform(pil_img)
            
        return pil_img, torch.tensor(label, dtype=torch.long)

def get_dataloaders(csv_path, img_dir, batch_size=32):
    """
    Handles train/val/test splitting (70/15/15) and dataset creation.
    Returns: train_loader, val_loader, test_loader
    """
    from sklearn.model_selection import train_test_split
    
    df = pd.read_csv(csv_path)
    
    # Split: Train(70) / Temp(30)
    train_df, tmp_df = train_test_split(df, test_size=0.3, stratify=df['diagnosis'], random_state=42)
    # Split: Val(15) / Test(15)
    val_df, test_df = train_test_split(tmp_df, test_size=0.5, stratify=tmp_df['diagnosis'], random_state=42)
    
    # Augmentation
    train_transform = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_test_transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = APTOSDataset(train_df, img_dir, transform=train_transform)
    val_dataset = APTOSDataset(val_df, img_dir, transform=val_test_transform)
    test_dataset = APTOSDataset(test_df, img_dir, transform=val_test_transform)
    
    # Handle Class Imbalance with WeightedRandomSampler
    class_counts = train_df['diagnosis'].value_counts().sort_index().values
    weights = 1.0 / class_counts
    sample_weights = [weights[label] for label in train_df['diagnosis']]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    print("Dataset setup successful.")
