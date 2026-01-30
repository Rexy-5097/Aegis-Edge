import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.quantization
from torch.utils.data import DataLoader
import numpy as np
import cv2

# Ensure project root is in path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.append(project_root)

# Internal pipeline imports
from src.utils.mock_data import generate_mock_dataset
from src.data_loader import create_dataloader, get_val_transforms
from src.models.ood_autoencoder import MicroAutoencoder
from src.models.core_models import TeacherModel, StudentModel
from src.training.losses import AegisLoss
from src.training.distillation_trainer import train_epoch
from src.inference.uncertainty_engine import AegisPredictor

def main():
    print("====================================================")
    print("      AEGIS-EDGE: END-TO-END VERIFICATION UNIT      ")
    print("====================================================")
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # -----------------------------------------------------
    # STEP 1: DATA SETUP
    # -----------------------------------------------------
    print("\n--- STEP 1: DATA SETUP ---")
    data_dir = os.path.join(project_root, "data/raw_mock")
    image_paths, labels = generate_mock_dataset(root_dir=data_dir, num_images=50)
    print(f"Dataset Ready: {len(image_paths)} images.")
    
    # Validation split reuse for simplicity or full usage
    # We will use same data for train/val in this mock check
    train_loader = create_dataloader(image_paths, labels, is_training=True, batch_size=8)
    val_loader = create_dataloader(image_paths, labels, is_training=False, batch_size=8)

    # -----------------------------------------------------
    # STEP 2: OOD SAFETY TRAINING
    # -----------------------------------------------------
    print("\n--- STEP 2: OOD SAFETY TRAINING ---")
    ood_model = MicroAutoencoder().to(device)
    mse_loss = nn.MSELoss()
    optimizer_ood = optim.Adam(ood_model.parameters(), lr=1e-3)
    
    # Train 1 Epoch
    print("Training OOD Autoencoder (1 Epoch)...")
    ood_model.train()
    for images, _ in train_loader:
        images = images.to(device)
        optimizer_ood.zero_grad()
        recon = ood_model(images)
        loss = mse_loss(recon, images)
        loss.backward()
        optimizer_ood.step()
        
    # Threshold computation
    print("Computing Threshold...")
    ood_model.eval()
    errors = []
    with torch.no_grad():
        for images, _ in val_loader:
            images = images.to(device)
            recon = ood_model(images)
            # MSE per image
            batch_errors = (images - recon).pow(2)
            # Mean over [C, H, W] -> (B,)
            batch_errors = batch_errors.mean(dim=[1, 2, 3])
            errors.extend(batch_errors.cpu().numpy())
            
    mean_e = np.mean(errors)
    std_e = np.std(errors)
    ood_threshold = mean_e + 3 * std_e
    
    # Save OOD Model
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(ood_model.state_dict(), "checkpoints/ood_autoencoder.pth")

    # -----------------------------------------------------
    # STEP 3: KNOWLEDGE DISTILLATION TRAINING
    # -----------------------------------------------------
    print("\n--- STEP 3: KNOWLEDGE DISTILLATION TRAINING ---")
    teacher = TeacherModel().to(device)
    teacher.eval() # Always frozen
    
    student = StudentModel().to(device)
    optimizer_s = optim.Adam(student.parameters(), lr=1e-3)
    
    # Loss setup (move pos_weight to device)
    loss_fn = AegisLoss().to(device)
    if hasattr(loss_fn.recall_bce, 'pos_weight') and loss_fn.recall_bce.pos_weight is not None:
        loss_fn.recall_bce.pos_weight = loss_fn.recall_bce.pos_weight.to(device)
    
    print("Running Distillation (1 Epoch)...")
    train_epoch(student, teacher, train_loader, optimizer_s, loss_fn, device)
    
    # Save Student Model
    student_model_path = "checkpoints/student_model.pth"
    torch.save(student.state_dict(), student_model_path)

    # -----------------------------------------------------
    # STEP 4: EXPORT
    # -----------------------------------------------------
    print("\n--- STEP 4: EXPORT ---")
    # Prep for export (cpu)
    student.cpu()
    student.eval()
    
    # Dynamic Quantization
    print("Applying Dynamic Quantization...")
    quantized_model = torch.quantization.quantize_dynamic(
        student, {nn.Linear}, dtype=torch.qint8
    )
    
    # Trace
    dummy_input = torch.randn(1, 3, 224, 224)
    traced_model = torch.jit.trace(quantized_model, dummy_input)
    
    export_path = "checkpoints/aegis_edge_quantized.pt"
    traced_model.save(export_path)
    
    # Size Measurement
    size_orig_mb = os.path.getsize(student_model_path) / (1024 * 1024)
    size_quant_mb = os.path.getsize(export_path) / (1024 * 1024)

    # -----------------------------------------------------
    # STEP 5: INFERENCE TEST
    # -----------------------------------------------------
    print("\n--- STEP 5: INFERENCE TEST ---")
    
    # 1. Load exported TorchScript model (verification only)
    try:
        loaded_jit = torch.jit.load(export_path)
        print(f"Exported model loaded successfully: {export_path}")
    except Exception as e:
        print(f"FAILED to load exported model: {e}")

    # 2. Initialize AegisPredictor
    # Note: AegisPredictor currently expects a .pth file to init StudentModel
    # We use the trained state_dict for functionality verification
    predictor = AegisPredictor(model_path=student_model_path, device=str(device))
    
    # 3. Load ONE synthetic image
    sample_path = image_paths[0]
    
    # Manual load + preprocess for prediction
    # We use the same 'val' transforms
    img_bgr = cv2.imread(sample_path)
    if img_bgr is None:
        print(f"Error loading image {sample_path}")
        return
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    transforms = get_val_transforms()
    augmented = transforms(image=img_rgb)
    input_tensor = augmented['image'].unsqueeze(0) # (1, 3, 224, 224)
    
    # 4. Run inference
    start_time = time.time()
    risk_score, uncertainty, decision = predictor.predict(input_tensor)
    end_time = time.time()
    
    inference_ms = (end_time - start_time) * 1000
    
    # Map decision string if needed
    if decision == "LOW RISK":
        decision_display = "SAFE"
    else:
        decision_display = decision

    print(f"Risk Score:  {risk_score:.4f}")
    print(f"Uncertainty: {uncertainty:.4f}")
    print(f"Decision:    {decision_display}")

    # -----------------------------------------------------
    # STEP 6: STATUS REPORT
    # -----------------------------------------------------
    print("\n--- STEP 6: STATUS REPORT ---")
    print("-----------------------------------------")
    print(f"| Metric                 | Value        |")
    print("-----------------------------------------")
    print(f"| OOD Threshold          | {ood_threshold:.6f}     |")
    print(f"| Original Model Size    | {size_orig_mb:.2f} MB      |")
    print(f"| Quantized Model Size   | {size_quant_mb:.2f} MB      |")
    print(f"| Inference Time         | {inference_ms:.2f} ms    |")
    print("-----------------------------------------")

if __name__ == "__main__":
    main()
