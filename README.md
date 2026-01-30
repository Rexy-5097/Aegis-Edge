# Aegis-Edge: Offline Medical Triage System

**A safety-critical, uncertainty-aware deep learning pipeline for offline edge deployment.**

## 1. Problem Context

In remote and low-resource environments, access to medical imaging experts is often intermittent or non-existent. While deep learning models offer a potential bridge, standard architectures (e.g., ResNet, DenseNet) are typically too heavy for edge devices, require consistent cloud connectivity, and lack the safety mechanisms necessary for clinical triage. A misclassification in such settings can be fatal; thus, a system must prioritize high recall (avoiding false negatives) and robustly reject out-of-distribution (OOD) inputs (e.g., non-medical images) to prevent "hallucinations."

**Aegis-Edge** addresses these challenges by providing a lightweight, autonomous triage system designed to operate strictly offline on commodity hardware (e.g., mobile CPUs), with integrated safety gates and uncertainty quantification to defer ambiguous cases to human experts.

## 2. System Overview

The system implements a sequential trust pipeline:

1.  **Input Validation (Safety Gate)**: An autoencoder-based anomaly detector rejects inputs that deviate from the expected medical distribution.
2.  **Inference (Student Model)**: A lightweight MobileNetV3-Small model, trained via Knowledge Distillation from a robust EfficientNet-B3 teacher, predicts risk probabilities.
3.  **Uncertainty Quantification**: Monte-Carlo (MC) Dropout is employed at inference time to estimate model uncertainty (prediction variance).
4.  **Triage logic**:
    - **Invalid**: Rejected by Safety Gate.
    - **Uncertain**: High variance > refer to expert.
    - **High Risk**: High probability > immediate attention.
    - **Safe**: Low probability AND low uncertainty.

## 3. Core Technical Contributions

### Out-of-Distribution (OOD) Safety Gate

A `MicroAutoencoder` is trained on the in-distribution medical dataset. Reconstruction error (MSE) serves as a proxy for "validity." Inputs exceeding a calibrated threshold (`mean + 3*std`) are blocked before reaching the classifier, preventing the system from processing irrelevant data (e.g., photos of floors, pets) which would otherwise yield arbitrary high-confidence predictions.

### Knowledge Distillation

To achieve edge-feasible latency without sacrificing the feature extraction capabilities of large models, we employ Knowledge Distillation. A frozen **EfficientNet-B3** (Teacher) supervises the training of a **MobileNetV3-Small** (Student). The student learns to mimic the teacher's logits, effectively compressing complex decision boundaries into a compact architecture (< 3MB).

### Uncertainty Estimation

Standard softmax probabilities are often poorly calibrated proxies for confidence. We implement **Monte-Carlo Dropout** during inference, performing multiple stochastic forward passes to generate a predictive distribution. High variance in this distribution acts as a flag for epistemic uncertainty, allowing the system to say "I don't know" rather than guessing.

### Interpretability

To facilitate human-in-the-loop validation, an edge-optimized **Grad-CAM** (Gradient-weighted Class Activation Mapping) engine computes visual attention maps on the CPU. This allows clinicians to verify _where_ the model is looking when making a decision.

## 4. Results & Method Constraints

- **Model Size**: ~2.9 MB (int8 quantized).
- **Inference Structure**: TorchScript export for JIT compilation.
- **Latency**: Optimized for CPU execution; MC Dropout scales linearly with pass count ($N=5$ standard).
- **Quantization**: Dynamic quantization (qint8) applied to linear layers to reduce memory footprint by ~75% vs. FP32.

## 5. Non-Clinical Disclaimer

**This software is a research artifact and is NOT a medical device.**

- It has not been cleared or approved by the FDA or any regulatory body.
- It is intended strictly for engineering evaluation and algorithmic research.
- It does **not** provide a medical diagnosis.
- It should **never** be used to guide patient care in a real-world setting without extensive further validation and regulatory compliance.

## 6. Reproducibility

The environment is fully containerized to ensure reproducibility.

### Prerequisites

- Docker Engine

### Running the System

1. **Build the container**:

   ```bash
   docker build -t aegis-edge .
   ```

2. **Run the Dashboard**:

   ```bash
   docker run -p 8501:8501 aegis-edge
   ```

3. **Access**:
   Navigate to `http://localhost:8501` to access the Streamlit interface.

## 7. Limitations & Future Work

1.  **Static OOD Threshold**: The current safety threshold is calculated offline. Deployment in new domains requires recalibration or adaptive thresholding.
2.  **Quantization Aware Training (QAT)**: The current model uses post-training dynamic quantization. QAT could further recover precision.
3.  **Federated Learning**: Future iterations should enable on-device weight updates without data centralization to preserve patient privacy.

## 8. License

MIT License. Copyright (c) 2026.
for Research Use Only.
