"""
Model wrapper for MedImageParse3D bone segmentation fine-tuning.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
import sys
import os

# Add MedImageParse3d to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'MedImageParse3d'))

from MedImageParse3d.modeling.seem import SEEMModel


class MedImageParse3DFinetune(nn.Module):
    """Fine-tuned MedImageParse3D model for bone segmentation."""
    
    def __init__(
        self,
        base_model: SEEMModel,
        num_bone_classes: int = 15,
        freeze_components: Optional[List[str]] = None
    ):
        """
        Args:
            base_model: Pre-trained MedImageParse3D model
            num_bone_classes: Number of bone classes to segment
            freeze_components: List of components to freeze during training
        """
        super().__init__()
        self.base_model = base_model
        self.num_bone_classes = num_bone_classes
        self.freeze_components = freeze_components or []
        
        # Add bone classification head
        self.bone_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.base_model.sem_seg_head.pixel_decoder.mask_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_bone_classes)
        )
        
        # Add object existence head
        self.object_existence_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.base_model.sem_seg_head.pixel_decoder.mask_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
        
        # Freeze specified components
        self._freeze_components()
    
    def _freeze_components(self):
        """Freeze specified model components."""
        if "backbone" in self.freeze_components:
            for param in self.base_model.backbone.parameters():
                param.requires_grad = False
        
        if "text_encoder" in self.freeze_components:
            if hasattr(self.base_model, 'text_encoder'):
                for param in self.base_model.text_encoder.parameters():
                    param.requires_grad = False
        
        if "pixel_decoder" in self.freeze_components:
            for param in self.base_model.sem_seg_head.pixel_decoder.parameters():
                param.requires_grad = False
    
    def load_pretrained_weights(self, checkpoint_path: str):
        """Load pretrained weights from checkpoint."""
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            
            # Handle different checkpoint formats
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
            
            # Load base model weights
            missing_keys, unexpected_keys = self.base_model.load_state_dict(state_dict, strict=False)
            
            print(f"Loaded pretrained weights from {checkpoint_path}")
            if missing_keys:
                print(f"Missing keys: {missing_keys}")
            if unexpected_keys:
                print(f"Unexpected keys: {unexpected_keys}")
                
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            raise
    
    def get_trainable_parameters(self) -> int:
        """Get the number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.
        
        Args:
            batch: Dictionary containing 'image' and 'text' keys
            
        Returns:
            Dictionary with predictions
        """
        # Extract inputs
        images = batch['image']  # [B, 3, H, W]
        texts = batch['text']   # List of text prompts
        
        # Forward through base model
        outputs = self.base_model(images, texts)
        
        # Extract features for auxiliary heads
        if hasattr(outputs, 'features'):
            features = outputs.features
        else:
            # Use the last layer features from pixel decoder
            features = outputs['pred_gmasks']
        
        # Bone classification
        bone_logits = self.bone_classifier(features)
        
        # Object existence prediction
        object_existence = self.object_existence_head(features)
        
        # Prepare output dictionary
        result = {
            'predictions': {
                'pred_gmasks': outputs['pred_gmasks'],
                'bone_logits': bone_logits,
                'object_existence': object_existence.squeeze(-1)
            }
        }
        
        # Add additional outputs if available
        if 'pred_logits' in outputs:
            result['predictions']['pred_logits'] = outputs['pred_logits']
        
        return result
    
    def configure_optimizers(self, config: Dict) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
        """Configure optimizer and scheduler with different learning rates."""
        
        # Group parameters by component
        param_groups = []
        
        # Backbone parameters
        if not ("backbone" in self.freeze_components):
            param_groups.append({
                'params': self.base_model.backbone.parameters(),
                'lr': config['training']['learning_rates']['backbone'],
                'name': 'backbone'
            })
        
        # Segmentation head parameters
        param_groups.append({
            'params': self.base_model.sem_seg_head.parameters(),
            'lr': config['training']['learning_rates']['head'],
            'name': 'seg_head'
        })
        
        # Text encoder parameters
        if hasattr(self.base_model, 'text_encoder') and not ("text_encoder" in self.freeze_components):
            param_groups.append({
                'params': self.base_model.text_encoder.parameters(),
                'lr': config['training']['learning_rates']['text_encoder'],
                'name': 'text_encoder'
            })
        
        # New components (bone classifier and object existence head)
        new_components_params = list(self.bone_classifier.parameters()) + list(self.object_existence_head.parameters())
        param_groups.append({
            'params': new_components_params,
            'lr': config['training']['learning_rates']['new_components'],
            'name': 'new_components'
        })
        
        # Create optimizer
        optimizer_config = config['training']['optimizer']
        optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=optimizer_config['weight_decay'],
            betas=(optimizer_config['beta1'], optimizer_config['beta2']),
            eps=optimizer_config['eps']
        )
        
        # Create scheduler
        scheduler_config = config['training']['scheduler']
        if scheduler_config['type'] == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=config['training']['max_epochs'],
                eta_min=scheduler_config['min_lr']
            )
        else:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=10,
                gamma=0.1
            )
        
        return optimizer, scheduler
