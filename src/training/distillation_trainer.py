import torch

def train_epoch(student, teacher, dataloader, optimizer, loss_fn, device):
    """
    Performs one epoch of Knowledge Distillation training.
    
    Args:
        student: Trainable StudentModel
        teacher: Frozen TeacherModel
        dataloader: Training DataLoader
        optimizer: Optimizer for student
        loss_fn: AegisLoss
        device: Torch device (cuda/mps/cpu)
        
    Returns:
        Average loss for the epoch
    """
    student.train()
    teacher.eval() # Teacher must never be updated
    
    running_loss = 0.0
    
    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        
        # 1. Forward Pass
        
        # Teacher: No grad context
        with torch.no_grad():
            teacher_logits = teacher(images)
            
        # Student: Gradients enabled
        student_logits = student(images)
        
        # 2. Compute Loss
        loss = loss_fn(student_logits=student_logits, 
                       teacher_logits=teacher_logits, 
                       targets=labels)
        
        # 3. Backward Pass
        optimizer.zero_grad()
        loss.backward()
        
        # Update ONLY student parameters
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        
    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss
