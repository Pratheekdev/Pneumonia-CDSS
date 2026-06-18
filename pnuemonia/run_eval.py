import os
import torch
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.models.fusion import LateFusionNetwork
from src.data.dataset import PneumoniaMultimodalDataset
from src.evaluate import evaluate_model

def get_transforms():
    val_transform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    return val_transform

def evaluate_test_set():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on device: {device}")
    
    test_csv = "data/test_clinical_local.csv"
    img_dir = "dataset"
    checkpoint_path = "checkpoints/best_model.pth"
    
    if not os.path.exists(test_csv):
        print(f"Test CSV not found: {test_csv}")
        return
        
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return

    # 1. Prepare Data
    transform = get_transforms()
    test_dataset = PneumoniaMultimodalDataset(test_csv, img_dir, transform=transform, is_dummy=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    # 2. Initialize Model
    model = LateFusionNetwork(num_classes=3, clinical_input_dim=4).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    # 3. Evaluate
    print("Running evaluation...")
    _, val_acc, val_prec, val_rec, val_f1 = evaluate_model(model, test_loader, device, criterion=None)
    
    print("\n" + "="*40)
    print(" MODEL EVALUATION RESULTS ")
    print("="*40)
    print(f"Overall Accuracy : {val_acc:.4f}\n")
    
    classes = ["Mild (0)", "Moderate (1)", "Severe (2)"]
    
    print(f"{'Class':<15} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 55)
    for i in range(3):
        print(f"{classes[i]:<15} | {val_prec[i]:<10.4f} | {val_rec[i]:<10.4f} | {val_f1[i]:<10.4f}")
    
    print("-" * 55)
    
    # Macro averages
    macro_prec = sum(val_prec) / 3
    macro_rec = sum(val_rec) / 3
    macro_f1 = sum(val_f1) / 3
    print(f"{'Macro Average':<15} | {macro_prec:<10.4f} | {macro_rec:<10.4f} | {macro_f1:<10.4f}")
    print("="*40)

if __name__ == "__main__":
    evaluate_test_set()
