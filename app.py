import streamlit as st
import torch
import numpy as np
import cv2
from PIL import Image
import sys
import os

# Init path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.models.ood_autoencoder import MicroAutoencoder
from src.inference.uncertainty_engine import AegisPredictor
from src.interpretability.grad_cam import EdgeGradCAM
from src.data_loader import get_val_transforms

# Page Config
st.set_page_config(page_title="Aegis-Edge Triage", layout="wide")
st.title("🛡️ Aegis-Edge Medical Triage")

# --- LOAD MODELS ---
@st.cache_resource
def load_resources():
    device = "cpu" # Safer for demo app stability
    
    # Load Predictor (loads StudentModel internally)
    # Checkpoints path
    student_path = "checkpoints/student_model.pth"
    if not os.path.exists(student_path):
        st.error(f"Checkpoint not found: {student_path}")
        return None, None, None
    
    predictor = AegisPredictor(model_path=student_path, device=device)
    
    # Load Autoencoder
    ood_model = MicroAutoencoder()
    ood_path = "checkpoints/ood_autoencoder.pth"
    if os.path.exists(ood_path):
        ood_model.load_state_dict(torch.load(ood_path, map_location=device))
    ood_model.eval()
    
    # Load Grad-CAM (Requires the student model object)
    grad_cam = EdgeGradCAM(predictor.model)
    
    return predictor, ood_model, grad_cam

predictor, ood_model, grad_cam = load_resources()

if not predictor:
    st.stop()

# --- SIDEBAR ---
with st.sidebar:
    st.header("Patient Data Intake")
    uploaded_file = st.file_uploader("Upload X-Ray / Oral Image", type=["jpg", "png", "jpeg"])

# --- PROCESS ---
if uploaded_file is not None:
    # 1. Preprocess
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1) # BGR
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Valid transforms
    transforms = get_val_transforms()
    processed = transforms(image=img_rgb)['image'].unsqueeze(0) # (1, 3, 224, 224)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(img_rgb, caption="Original Input", use_container_width=True)

    # --- STEP 1: OOD SAFETY CHECK ---
    st.divider()
    st.subheader("1. Safety Gate")
    
    # Run OOD
    with torch.no_grad():
        recon = ood_model(processed)
        loss = (processed - recon).pow(2).mean().item()
    
    # Hardcoded threshold from verification (approx 0.0076) 
    # In prod, load from config. Using conservative value for demo.
    OOD_THRESHOLD = 0.015 
    
    if loss > OOD_THRESHOLD:
        st.error(f"⛔ INVALID INPUT DETECTED (OOD Score: {loss:.4f})")
        st.warning("System Halted. Please upload a valid medical scan.")
        st.stop()
    else:
        st.success(f"✅ Valid Medical Image (OOD Score: {loss:.4f})")

    # --- STEP 2: INFERENCE ---
    st.divider()
    st.subheader("2. AI Diagnosis")
    
    risk, unc, status = predictor.predict(processed)
    
    c1, c2, c3 = st.columns(3)
    c1.metric("Risk Score", f"{risk:.1%}")
    c2.metric("Uncertainty", f"{unc:.4f}")
    
    if status == "UNCERTAIN":
        c3.warning(f"⚠️ {status}")
        st.error("Result INDETERMINATE. High model uncertainty. Please Retake Image.")
    elif status == "HIGH RISK":
        c3.error(f"🚨 {status}")
    else:
        c3.success(f"🛡️ {status}")

    # --- STEP 3: EXPLAINABILITY ---
    if status != "UNCERTAIN":
        st.divider()
        st.subheader("3. Explainability (Grad-CAM)")
        
        heatmap, _ = grad_cam.generate(processed)
        
        st.image(heatmap, caption="AI Attention Map (Red = Suspicious Region)", use_container_width=True)

else:
    st.info("Please upload an image to begin triage.")
