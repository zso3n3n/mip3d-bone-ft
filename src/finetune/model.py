"""
Fine-tuned model class for MedImageParse3D bone segmentation.
Extends the base model with training-specific functionality.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, List


class MedImageParse3DFinetune(nn.Module):
    """Fine-tuned version of MedImageParse3D for bone segmentation."""
    
    def __init__(self, base_model, num_bone_classes: int = 17, freeze_components: Optional[List[str]] = None):
        """
        Args:
            base_model: Pre-trained MedImageParse3D model
            num_bone_classes: Number of bone classes for segmentation
            freeze_components: List of components to freeze ['backbone', 'text_encoder', 'pixel_decoder']
        """
        super().__init__()
        
        # Copy components from base model
        self.backbone = base_model.backbone
        self.sem_seg_head = base_model.sem_seg_head
        self.pixel_mean = base_model.pixel_mean
        self.pixel_std = base_model.pixel_std
        self.convolute_outputs = base_model.convolute_outputs
        
        if hasattr(base_model, 'output_deconv'):
            self.output_deconv = base_model.output_deconv
        if hasattr(base_model, 'output_conv'):
            self.output_conv = base_model.output_conv
        
        # Add bone-specific classification head
        self.num_bone_classes = num_bone_classes
        self.bone_classifier = nn.Linear(
            self.sem_seg_head.predictor.hidden_dim, 
            num_bone_classes
        )
        
        # Object existence classifier (for filtering empty masks)
        self.object_existence_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.sem_seg_head.predictor.num_queries, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
        
        # Define bone class names for text-to-class mapping
        self.bone_classes = [
            "femur left", "femur right", "tibia left", "tibia right",
            "fibula left", "fibula right", "patella left", "patella right",
            "humerus left", "humerus right", "scapula left", "scapula right", 
            "clavicle left", "clavicle right", "hip left", "hip right", "sacrum"
        ]
        
        # Freeze specified components
        if freeze_components:
            self.freeze_components(freeze_components)
        
    def convolution_procedure(self, image, pred_gmasks):
        """Upsample prediction masks to original resolution."""
        if not self.convolute_outputs:
            return pred_gmasks.mean(dim=1, keepdim=True)
            
        image_256 = F.interpolate(
            image, size=(256, 256), mode="bilinear", align_corners=False
        )
        image_512 = F.interpolate(
            image, size=(512, 512), mode="bilinear", align_corners=False
        )

        mean_mask = pred_gmasks.mean(dim=1, keepdim=True)
        pred_gmasks_512 = F.interpolate(
            mean_mask, size=(512, 512), mode="bilinear", align_corners=False
        )

        stack_256 = torch.cat((image_256, pred_gmasks), dim=1)
        deconv_output = self.output_deconv(stack_256)

        stack_512 = torch.cat((image_512, deconv_output), dim=1)
        outputs_1_channel = self.output_conv(stack_512)

        stacked_tensor = torch.cat((outputs_1_channel, pred_gmasks_512), dim=1)
        averaged_results = stacked_tensor.mean(dim=1, keepdim=True)

        return averaged_results
    
    def map_text_to_class_id(self, text_prompts: List[str]) -> torch.Tensor:
        """Map text prompts to bone class IDs."""
        class_ids = []
        
        for text in text_prompts:
            text_lower = text.lower().strip()
            
            # Find matching bone class
            class_id = 0  # Default to background
            for i, bone_class in enumerate(self.bone_classes):
                if bone_class in text_lower:
                    class_id = i + 1  # +1 for background class at 0
                    break
            
            class_ids.append(class_id)
        
        return torch.tensor(class_ids, dtype=torch.long)
    
    def forward_train(self, inputs: Dict) -> Dict:
        """Forward pass for training."""
        image = inputs["image"]
        text = inputs["text"] if "text" in inputs else None
        
        if image is None:
            raise ValueError("Image is required input")
        
        # Normalize image
        pixel_mean = self.pixel_mean.to(image.device)
        pixel_std = self.pixel_std.to(image.device)
        image = (image - pixel_mean) / pixel_std
        
        # Get image features from backbone
        image_embedding = self.backbone(image)
        
        # Get segmentation predictions
        seg_outputs = self.sem_seg_head.forward(
            image_features=image_embedding, 
            text=text, 
            image=None
        )
        
        # Process masks through convolution procedure
        pred_gmasks = self.convolution_procedure(image, seg_outputs["pred_gmasks"])
        
        # Object existence prediction
        object_existence = self.object_existence_head(seg_outputs["pred_gmasks"])
        
        # Bone classification (if text prompts provided)
        bone_logits = None
        if text is not None:
            # Use pooled mask features for classification
            mask_features = seg_outputs["pred_gmasks"].mean(dim=[2, 3])  # Global average pooling
            bone_logits = self.bone_classifier(mask_features.mean(dim=1))  # Average across queries
        
        outputs = {
            "pred_gmasks": pred_gmasks,
            "object_existence": object_existence.squeeze(-1),
            "bone_logits": bone_logits,
            "raw_masks": seg_outputs["pred_gmasks"]
        }
        
        return {"predictions": outputs}
    
    def forward_eval(self, inputs: Dict) -> Dict:
        """Forward pass for evaluation/inference."""
        image = inputs["image"]
        text = inputs["text"] if "text" in inputs else None
        
        if image is None:
            raise ValueError("Image is required input")
        
        # Normalize image
        pixel_mean = self.pixel_mean.clone().detach().view(1, 3, 1, 1).to(image.device)
        pixel_std = self.pixel_std.clone().detach().view(1, 3, 1, 1).to(image.device)
        image = (image - pixel_mean) / pixel_std
        
        # Get image features from backbone
        image_embedding = self.backbone(image)
        
        # Get segmentation predictions
        seg_outputs = self.sem_seg_head.forward_eval(
            image_features=image_embedding,
            text=text,
            image=None
        )
        
        # Process masks through convolution procedure
        pred_gmasks = self.convolution_procedure(image, seg_outputs["pred_gmasks"])
        
        # Object existence prediction
        object_existence = self.object_existence_head(seg_outputs["pred_gmasks"])
        
        # Bone classification
        bone_logits = None
        bone_probs = None
        if text is not None:
            mask_features = seg_outputs["pred_gmasks"].mean(dim=[2, 3])
            bone_logits = self.bone_classifier(mask_features.mean(dim=1))
            bone_probs = F.softmax(bone_logits, dim=-1)
        
        outputs = {
            "pred_gmasks": pred_gmasks,
            "object_existence": object_existence.squeeze(-1),
            "bone_logits": bone_logits,
            "bone_probs": bone_probs,
            "raw_masks": seg_outputs["pred_gmasks"]
        }
        
        return {"predictions": outputs}
    
    def forward(self, inputs: Dict, mode: str = "train") -> Dict:
        """Forward pass with mode selection."""
        if mode == "train":
            return self.forward_train(inputs)
        elif mode == "eval":
            return self.forward_eval(inputs)
        else:
            raise ValueError(f"Unknown mode {mode}. Use 'train' or 'eval'.")
    
    def load_pretrained_weights(self, checkpoint_path: str):
        """Load pretrained weights from base MedImageParse3D model."""
        from safetensors.torch import load_file
        
        if checkpoint_path.endswith(".safetensors"):
            state_dict = load_file(checkpoint_path)
        else:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            state_dict = {
                k[6:] if k.startswith("model.") else k: v
                for k, v in checkpoint["state_dict"].items()
            }
        
        # Load weights that match, ignore new components
        missing_keys, unexpected_keys = self.load_state_dict(state_dict, strict=False)
        
        print(f"Loaded pretrained weights from {checkpoint_path}")
        print(f"Missing keys: {len(missing_keys)} (expected for new components)")
        print(f"Unexpected keys: {len(unexpected_keys)}")
        
        return missing_keys, unexpected_keys
    
    def freeze_components(self, components: List[str]):
        """Freeze specific model components."""
        for component in components:
            if component == "backbone":
                for param in self.backbone.parameters():
                    param.requires_grad = False
            elif component == "text_encoder":
                if hasattr(self.sem_seg_head, 'predictor') and hasattr(self.sem_seg_head.predictor, 'language_encoder'):
                    for param in self.sem_seg_head.predictor.language_encoder.parameters():
                        param.requires_grad = False
            elif component == "pixel_decoder":
                for param in self.sem_seg_head.pixel_decoder.parameters():
                    param.requires_grad = False
        
        print(f"Frozen components: {components}")
    
    def unfreeze_all(self):
        """Unfreeze all model parameters."""
        for param in self.parameters():
            param.requires_grad = True
        print("All parameters unfrozen")
    
    def get_trainable_parameters(self) -> int:
        """Get number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_parameter_groups(self) -> Dict[str, List]:
        """Get parameter groups for different learning rates."""
        backbone_params = []
        head_params = []
        text_encoder_params = []
        new_params = []  # Newly added components
        
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
                
            if 'backbone' in name:
                backbone_params.append(param)
            elif 'language_encoder' in name or 'text' in name:
                text_encoder_params.append(param)
            elif 'bone_classifier' in name or 'object_existence_head' in name:
                new_params.append(param)
            else:
                head_params.append(param)
        
        return {
            'backbone': backbone_params,
            'head': head_params,
            'text_encoder': text_encoder_params,
            'new_components': new_params
        }
