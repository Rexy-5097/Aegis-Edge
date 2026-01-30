import torch
import torch.nn as nn
from typing import Tuple

# Adjust python path to include proj root if necessary, or assume installed as package
# Here we import relative to where this file will be executed or dependent on PYTHONPATH
from src.models.core_models import StudentModel

class AegisPredictor:
    """
    Inference Engine for Aegis-Edge.
    Uses Monte-Carlo (MC) Dropout to estimate uncertainty.
    """
    def __init__(self, model_path: str, device: str):
        """
        Args:
            model_path: Path to the .pth checkpoint
            device: 'cpu', 'cuda', or 'mps'
        """
        self.device = torch.device(device)
        self.model = StudentModel()
        
        # Load weights
        # In a real scenario, we'd handle map_location carefully.
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        
        self.model.to(self.device)
        self.model.eval()
        
        # Critical: Enable dropout during inference for uncertainty estimation
        self._enable_dropout()

    def _enable_dropout(self):
        """
        Forces Dropout layers to 'train' mode so they remain active during evaluation.
        """
        for m in self.model.modules():
            if isinstance(m, nn.Dropout):
                m.train()

    def predict(self, image_tensor: torch.Tensor, num_passes: int = 5) -> Tuple[float, float, str]:
        """
        Perform uncertainty-aware prediction.
        
        Args:
            image_tensor: Preprocessed image tensor (1, 3, 224, 224)
            num_passes: Number of MC dropout forward passes
            
        Returns:
            mean_prob: Average probability across passes
            variance_prob: Variance of probability across passes
            status: "HIGH RISK", "LOW RISK", or "UNCERTAIN"
        """
        image_tensor = image_tensor.to(self.device)
        probs_list = []
        
        with torch.no_grad():
            for _ in range(num_passes):
                logits = self.model(image_tensor)
                probs = torch.sigmoid(logits)
                probs_list.append(probs.item())
        
        probs_tensor = torch.tensor(probs_list)
        
        mean_prob = probs_tensor.mean().item()
        variance_prob = probs_tensor.var().item()
        
        # Decision Logic
        if variance_prob > 0.05:
            status = "UNCERTAIN"
        elif mean_prob > 0.5:
            status = "HIGH RISK"
        else:
            status = "LOW RISK"
            
        return mean_prob, variance_prob, status
