import os
import sys
import torch
import torch.nn as nn
import torch.quantization

# Adjust python path to include proj root
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.models.core_models import StudentModel

def export_model():
    # 1. Load trained StudentModel
    # Note: In a real pipeline, we'd load weights. Here we instantiate for export demo.
    model = StudentModel()
    model.eval()
    
    # 2. Apply dynamic quantization
    # Target layers: nn.Linear
    # dtype: torch.qint8
    print("Quantizing model...")
    quantized_model = torch.quantization.quantize_dynamic(
        model, 
        {nn.Linear}, 
        dtype=torch.qint8
    )
    
    # 3. Create dummy input tensor
    dummy_input = torch.randn(1, 3, 224, 224)
    
    # 4. Trace model
    print("Tracing model...")
    traced_model = torch.jit.trace(quantized_model, dummy_input)
    
    # 5. Save model
    output_path = "aegis_edge_quantized.pt"
    traced_model.save(output_path)
    print(f"Model saved to {output_path}")
    
    # Verification
    # For demonstration, we save the unquantized model too to compare
    original_path = "aegis_edge_original_temp.pt"
    torch.save(model.state_dict(), original_path)
    
    original_size = os.path.getsize(original_path) / (1024 * 1024)
    quantized_size = os.path.getsize(output_path) / (1024 * 1024)
    
    print("----------------------------------------------------")
    print(f"Original Model Size (Approx Weights): {original_size:.2f} MB")
    print(f"Quantized Model Size:                 {quantized_size:.2f} MB")
    print("----------------------------------------------------")
    
    # Cleanup temp file
    if os.path.exists(original_path):
        os.remove(original_path)

if __name__ == "__main__":
    export_model()
