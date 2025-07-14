"""
Refactored MedImageParse3D model for bone segmentation fine-tuning.
Eliminates double computation and provides proper component freezing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import os
import sys
from typing import Dict
import hydra
from hydra.core.global_hydra import GlobalHydra
from safetensors.torch import load_file



class MedImageParse3DFinetune(nn.Module):
    """
    Refactored MedImageParse3D model for bone segmentation fine-tuning.
    
    This model extracts components from the base model and reorganizes them
    into a single-pass architecture with auxiliary heads to support fine-tuning.
    The auxiliary heads help the model learn better bone-specific features.
    """
    
    def __init__(self, base_model_checkpoint: str, config: Dict):
        super().__init__()
        
        self.config = config
        self.num_bone_classes = config['model']['num_bone_classes']
        self.freeze_components = config['model'].get('freeze_components', [])
        
        # Build and load the base model with weights
        self._build_and_load_base_model(base_model_checkpoint)
        
        # Create auxiliary heads
        self._create_auxiliary_heads()
        
        # Apply component freezing
        self._freeze_components_()
        
        # Log architecture
        self._log_architecture()
    
    def _build_and_load_base_model(self, checkpoint_path: str):
        """Build the base model from config and load pretrained weights."""
        logging.info("Building base model from configuration...")
        
        # Initialize Hydra for model building
        if GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()
        
        # Get the absolute directory containing the configs
        config_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "MedImageParse3d", "configs"))
        
        # Initialize Hydra with absolute path using initialize_config_dir
        hydra.initialize_config_dir(config_dir=config_dir, job_name="model_build", version_base="1.1")
        cfg = hydra.compose(config_name="seem_model")
        
        # Build the model from configuration
        temp_base_model = hydra.utils.instantiate(cfg, _convert_="object")
        
        # Clean up Hydra
        GlobalHydra.instance().clear()
        
        logging.info("Loading pretrained weights...")
        
        # Load pretrained weights
        if checkpoint_path.endswith(".safetensors"):
            state_dict = load_file(checkpoint_path)
        else:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            if "state_dict" in checkpoint:
                state_dict = {
                    k[6:] if k.startswith("model.") else k: v
                    for k, v in checkpoint["state_dict"].items()
                }
            else:
                state_dict = checkpoint
        
        # Load weights with proper error handling
        missing_keys, unexpected_keys = temp_base_model.load_state_dict(state_dict, strict=False)
        
        if missing_keys:
            logging.warning(f"Missing keys in checkpoint: {missing_keys}")
        if unexpected_keys:
            logging.warning(f"Unexpected keys in checkpoint: {unexpected_keys}")
        
        logging.info("Extracting model components...")
        
        # Extract core components with their trained weights
        self.backbone = temp_base_model.backbone
        self.pixel_decoder = temp_base_model.sem_seg_head.pixel_decoder
        self.seg_predictor = temp_base_model.sem_seg_head.predictor
        
        # Extract normalization parameters
        self.pixel_mean = temp_base_model.pixel_mean
        self.pixel_std = temp_base_model.pixel_std
        
        # Extract optional output layers if they exist
        if hasattr(temp_base_model, 'output_deconv'):
            self.output_deconv = temp_base_model.output_deconv
        if hasattr(temp_base_model, 'output_conv'):
            self.output_conv = temp_base_model.output_conv
            
        # Get mask_dim for auxiliary heads
        self.mask_dim = self.pixel_decoder.mask_dim
        
        # Clean up temporary model
        del temp_base_model
        torch.cuda.empty_cache()
        
        logging.info("✅ Base model built and weights loaded successfully")
    
    def _create_auxiliary_heads(self):
        """Create auxiliary heads for bone classification and object existence."""
        logging.info("Creating auxiliary heads...")
        
        # Bone classification head
        self.bone_classifier = nn.Sequential(
            nn.Linear(self.mask_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, self.num_bone_classes)
        )
        
        # Object existence head (no sigmoid - using BCEWithLogitsLoss)
        self.object_existence_head = nn.Sequential(
            nn.Linear(self.mask_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 1)
        )
        
        logging.info("✅ Auxiliary heads created")
    
    def _freeze_components_(self):
        """Apply freezing to specified components with proper naming."""
        logging.info(f"Applying component freezing: {self.freeze_components}")
        
        freeze_map = {
            'backbone': self.backbone,
            'pixel_decoder': self.pixel_decoder,
            'seg_predictor': self.seg_predictor,
            'output_deconv': getattr(self, 'output_deconv', None),
            'output_conv': getattr(self, 'output_conv', None)
        }
        
        # Handle language encoder separately as it's nested
        if hasattr(self.seg_predictor, 'language_encoder'):
            freeze_map['language_encoder'] = self.seg_predictor.language_encoder
        if hasattr(self.seg_predictor, 'text_encoder'):
            freeze_map['text_encoder'] = self.seg_predictor.text_encoder
            
        frozen_params = 0
        total_params = 0
        
        for component_name in self.freeze_components:
            if component_name in freeze_map and freeze_map[component_name] is not None:
                component = freeze_map[component_name]
                for param in component.parameters():
                    param.requires_grad = False
                    frozen_params += param.numel()
                logging.info(f"🧊 Frozen component: {component_name}")
            else:
                logging.warning(f"⚠️ Component not found for freezing: {component_name}")
        
        # Count total parameters
        for param in self.parameters():
            total_params += param.numel()
            
        logging.info(f"Frozen {frozen_params:,} / {total_params:,} parameters ({frozen_params/total_params*100:.1f}%)")
    
    def _log_architecture(self):
        """Log model architecture information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        logging.info("="*80)
        logging.info("MODEL ARCHITECTURE SUMMARY")
        logging.info("="*80)
        logging.info(f"Total parameters: {total_params:,}")
        logging.info(f"Trainable parameters: {trainable_params:,}")
        logging.info(f"Frozen parameters: {total_params - trainable_params:,}")
        logging.info(f"Trainable ratio: {trainable_params/total_params*100:.1f}%")
        logging.info(f"Number of bone classes: {self.num_bone_classes}")
        logging.info(f"Mask dimension: {self.mask_dim}")
        logging.info(f"Frozen components: {self.freeze_components}")
        logging.info("="*80)
    
    def get_component_parameters(self):
        """Get parameters grouped by component for optimizer setup."""
        component_params = {}
        
        # Core components
        component_params['backbone'] = list(self.backbone.parameters())
        component_params['pixel_decoder'] = list(self.pixel_decoder.parameters())
        component_params['seg_predictor'] = list(self.seg_predictor.parameters())
        
        # Auxiliary heads
        component_params['bone_classifier'] = list(self.bone_classifier.parameters())
        component_params['object_existence_head'] = list(self.object_existence_head.parameters())
        
        # Optional output layers
        if hasattr(self, 'output_deconv'):
            component_params['output_deconv'] = list(self.output_deconv.parameters())
        if hasattr(self, 'output_conv'):
            component_params['output_conv'] = list(self.output_conv.parameters())
            
        # Handle nested language/text encoder
        if hasattr(self.seg_predictor, 'language_encoder'):
            component_params['language_encoder'] = list(self.seg_predictor.language_encoder.parameters())
        if hasattr(self.seg_predictor, 'text_encoder'):
            component_params['text_encoder'] = list(self.seg_predictor.text_encoder.parameters())
        
        # Filter out empty parameter lists and frozen parameters
        filtered_params = {}
        for name, params in component_params.items():
            trainable_params = [p for p in params if p.requires_grad]
            if trainable_params:
                filtered_params[name] = trainable_params
        
        return filtered_params
    
    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Single-pass forward through the model with auxiliary outputs.
        
        Args:
            inputs: Dictionary containing 'image' and optionally 'text'
            
        Returns:
            Dictionary with segmentation predictions and auxiliary outputs
        """
        image = inputs["image"]
        text = inputs.get("text", None)
        
        # Normalize input
        pixel_mean = self.pixel_mean.to(image.device)
        pixel_std = self.pixel_std.to(image.device)
        normalized_image = (image - pixel_mean) / pixel_std
        
        # Extract features through backbone
        image_features = self.backbone(normalized_image)
        
        # Process through pixel decoder
        mask_features, transformer_encoder_features, multi_scale_features = (
            self.pixel_decoder.forward_features(image_features)
        )
        
        # Prepare extra inputs for predictor
        extra = {}
        class_emb = None
        logit_scale = None
        
        # Handle text encoding if available
        if hasattr(self.seg_predictor, 'language_encoder') and text is not None:
            logit_scale = self.seg_predictor.language_encoder.logit_scale
            gtext = self.seg_predictor.language_encoder.get_text_token_embeddings(
                text, name="grounding", token=False, norm=False
            )
            token_emb = gtext["token_emb"]
            tokens = gtext["tokens"]
            class_emb = gtext["class_emb"]
            
            query_emb = nn.utils.rnn.pad_sequence(
                [
                    _token_emb[_tokens.bool()]
                    for _token_emb, _tokens in zip(token_emb, tokens["attention_mask"])
                ],
                padding_value=-1,
            )
            
            non_zero_query_mask = query_emb.sum(dim=-1) == -query_emb.shape[-1]
            query_emb[non_zero_query_mask] = 0
            
            extra["grounding_tokens"] = query_emb
            extra["grounding_nonzero_mask"] = non_zero_query_mask.t()
        
        # Get predictions from segmentation predictor
        predictions = self.seg_predictor(
            x=multi_scale_features, 
            mask_features=mask_features, 
            mask=None, 
            extra=extra
        )
        
        # Add language info to predictions
        predictions["class_emb"] = class_emb
        predictions["logit_scale"] = logit_scale
        
        # Apply optional output convolutions
        if hasattr(self, 'output_deconv') and hasattr(self, 'output_conv'):
            pred_gmasks = predictions.get("pred_gmasks", predictions.get("pred_masks"))
            if pred_gmasks is not None:
                # Apply convolution procedure for upscaling
                predictions["pred_gmasks"] = self._convolution_procedure(normalized_image, pred_gmasks)
        else:
            # Simple mean if no convolution layers
            pred_gmasks = predictions.get("pred_gmasks", predictions.get("pred_masks"))
            if pred_gmasks is not None:
                predictions["pred_gmasks"] = pred_gmasks.mean(dim=1, keepdim=True)
        
        # Generate auxiliary predictions
        # Use global average pooling on mask features for auxiliary heads
        if mask_features.dim() == 4:  # [B, C, H, W]
            global_features = F.adaptive_avg_pool2d(mask_features, (1, 1)).flatten(1)
        elif mask_features.dim() == 5:  # [B, C, D, H, W]
            global_features = F.adaptive_avg_pool3d(mask_features, (1, 1, 1)).flatten(1)
        else:
            global_features = mask_features.mean(dim=tuple(range(2, mask_features.dim())))
        
        # Auxiliary predictions
        bone_logits = self.bone_classifier(global_features)
        existence_logits = self.object_existence_head(global_features)
        
        # Combine all outputs
        outputs = {
            'predictions': {
                **predictions,  # This includes pred_gmasks, class_emb, logit_scale, etc.
                'bone_logits': bone_logits,
                'object_existence': existence_logits,
            },
            'global_features': global_features
        }

        return outputs
    
    def _convolution_procedure(self, image, pred_gmasks):
        """Apply upscaling convolution procedure from the original model."""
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


def create_ft_model(config: Dict, base_model_checkpoint: str) -> MedImageParse3DFinetune:
    """
    Create a fine-tuned MedImageParse3D model from configuration.
    
    Args:
        config: Training configuration dictionary
        base_model_checkpoint: Path to pre-trained base model checkpoint
        
    Returns:
        Configured MedImageParse3DFinetune model
    """
    logging.info("Creating fine-tuned model from configuration...")
    
    model = MedImageParse3DFinetune(
        base_model_checkpoint=base_model_checkpoint,
        config=config
    )
    
    return model