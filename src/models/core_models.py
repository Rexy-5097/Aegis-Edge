import torch
import torch.nn as nn
import torchvision.models as models

class TeacherModel(nn.Module):
    """
    Teacher Model: EfficientNet-B3
    FROZEN reference model for knowledge distillation.
    """
    def __init__(self):
        super(TeacherModel, self).__init__()
        # Load pre-trained weights
        self.model = models.efficientnet_b3(weights="DEFAULT")
        
        # Replace classifier head with a single output logit
        # EfficientNet-B3 classifier structure: Sequential(Dropout, Linear)
        # We replace the final Linear layer to output 1 class
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, 1)
        
        # FREEZE the entire model
        for param in self.model.parameters():
            param.requires_grad = False
            
    def forward(self, x):
        return self.model(x)

class StudentModel(nn.Module):
    """
    Student Model: MobileNetV3-Small
    Trainable model optimized for edge deployment.
    """
    def __init__(self):
        super(StudentModel, self).__init__()
        # Load pre-trained weights
        self.model = models.mobilenet_v3_small(weights="DEFAULT")
        
        # Modify classifier head
        # MobileNetV3 classifier structure: Sequential(Linear, Hardswish, Dropout, Linear)
        # We keep the structure but ensure our custom head layout
        
        # Access the classifier sequential block
        # The last layer is the prediction layer
        in_features = self.model.classifier[-1].in_features
        
        # Replace the last linear layer with: Dropout(0.2) -> Linear(1)
        # Note: MobileNetV3 already has dropout before the final layer in its default config, 
        # but we explicitily insert/replace to match the requirement:
        # "Insert Dropout(p=0.2) immediately BEFORE the classifier head"
        
        self.model.classifier[-1] = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, 1)
        )
        
    def forward(self, x):
        return self.model(x)
