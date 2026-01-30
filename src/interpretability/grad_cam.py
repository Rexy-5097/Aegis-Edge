import torch
import torch.nn.functional as F
import numpy as np
import cv2

class EdgeGradCAM:
    """
    Lightweight Grad-CAM implementation for Edge devices.
    Designed for CPU execution to ensure stability.
    """
    def __init__(self, model):
        """
        Args:
            model: Trained StudentModel instance.
        """
        self.model = model
        self.model.eval()
        self.model.cpu() # Force CPU for Grad-CAM safety
        
        # Target layer: Last convolutional layer of features
        # MobileNetV3-Small features block
        self.target_layer = self.model.model.features[-1]
        
        self.gradients = None
        self.activations = None
        
        # Hooks
        self.target_layer.register_forward_hook(self._save_activations)
        self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self.activations = output.detach().cpu()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach().cpu()

    def generate(self, image_tensor):
        """
        Generates Grad-CAM heatmap for the given image.
        
        Args:
            image_tensor: Preprocessed image (1, 3, 224, 224)
            
        Returns:
            heatmap_overlay: Image with heatmap overlay (224, 224, 3)
            heatmap_raw: Raw heatmap (224, 224)
        """
        image_tensor = image_tensor.cpu()
        
        # 1. Forward Pass
        # Enable grad even in eval mode for Grad-CAM
        self.model.zero_grad()
        logits = self.model(image_tensor)
        prob = torch.sigmoid(logits)
        
        # 2. Backward Pass
        # Target: maximize "Risk" class (probability 1.0 logic, or just raw scalar)
        # We backprop on the probability itself
        prob.backward()
        
        # 3. Compute Grad-CAM
        # Global Average Pooling of Gradients -> Weights
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        
        # Weighted sum of feature maps
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        
        # ReLU
        cam = F.relu(cam)
        
        # Normalize to [0, 1]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-7)
        
        # Resize to 224x224
        cam = cam.squeeze().numpy()
        cam = cv2.resize(cam, (224, 224))
        
        # 4. Visualization
        # Convert to heatmap
        heatmap = (cam * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # Prepare original image for overlay
        # Denormalize is complex, assuming simple visualization here
        # We just take the input tensor, assuming it's roughly [0,1] or standard normalized
        # Proper inverse transform is ideal, but for overlay we can use the tensor values if in [0,1]
        # or just expect visual approximation.
        # Ideally we use the original image before normalization, but here we only have tensor.
        # We will assume tensor is normalized standardly.
        # Detailed inverse: (img * std) + mean.
        # Mean (0,0,0), Std (1,1,1) was used in data_loader, so tensor IS [0,1].
        
        original_img = image_tensor.squeeze().permute(1, 2, 0).numpy()
        original_img = (original_img * 255).astype(np.uint8)
        original_img = cv2.cvtColor(original_img, cv2.COLOR_RGB2BGR)
        
        # Alpha blending
        overlay = cv2.addWeighted(original_img, 0.6, heatmap_colored, 0.4, 0)
        overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB) # Back to RGB for display
        
        return overlay, cam
