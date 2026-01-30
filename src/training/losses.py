import torch
import torch.nn as nn
import torch.nn.functional as F

class AegisLoss(nn.Module):
    """
    Custom Loss Function for Aegis-Edge.
    Combines Knowledge Distillation and Recall-Weighted BCE.
    """
    def __init__(self):
        super(AegisLoss, self).__init__()
        # Component B: Recall-Weighted BCE
        # heavily penalizes False Negatives
        self.recall_bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0]))
        self.temperature = 4.0

    def forward(self, student_logits, teacher_logits, targets):
        """
        Args:
            student_logits: Logits from the student model (B, 1)
            teacher_logits: Logits from the teacher model (B, 1)
            targets: Ground truth labels (B, 1)
        """
        
        # --- Component A: Distillation Loss (Binary-Safe) ---
        # Use temperature T = 4.0
        # Formula: BCE(sigmoid(student/T), sigmoid(teacher/T)) * T^2
        
        soft_student = torch.sigmoid(student_logits / self.temperature)
        soft_teacher = torch.sigmoid(teacher_logits / self.temperature)
        
        # We use BCELoss because inputs are already probabilities (after sigmoid)
        distillation_loss = F.binary_cross_entropy(soft_student, soft_teacher) * (self.temperature ** 2)
        
        # --- Component B: Recall-Weighted BCE ---
        # BCEWithLogitsLoss takes raw logits and targets
        # Make sure targets are float and shape matches
        targets = targets.view_as(student_logits).float()
        recall_loss = self.recall_bce(student_logits, targets)
        
        # --- Final Loss ---
        total_loss = 0.5 * distillation_loss + 0.5 * recall_loss
        
        return total_loss
