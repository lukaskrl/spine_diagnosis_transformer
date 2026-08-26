from typing import Dict, List

import torch
import torch.nn as nn
from mmcv.cnn import Linear
from mmcv.cnn.bricks.transformer import FFN
from mmengine.model import BaseModule
from mmengine.structures import InstanceData
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import SampleList


@MODELS.register_module()
class DeformableDETR3DMultiTaskHead(BaseModule):
    """Multi-task head for DeformableDETR3D supporting parallel classification and regression.

    This head performs both:
    - Classification (e.g., diagnosis prediction)
    - Regression (e.g., BMD prediction)

    Both tasks share the same decoder features but have separate branches.

    Args:
        num_classes (int): Number of classification classes.
        embed_dims (int): Feature dimension from decoder. Defaults to 256.
        num_cls_fcs (int): Number of FC layers in classification branch.
            Defaults to 2.
        num_reg_fcs (int): Number of FC layers in regression branch.
            Defaults to 2.
        loss_cls (dict): Config for classification loss.
        loss_reg (dict): Config for regression loss.
        cls_loss_weight (float): Weight for classification loss. Defaults to 1.0.
        reg_loss_weight (float): Weight for regression loss. Defaults to 1.0.
        share_pred_layer (bool): Whether to share prediction layers across
            decoder layers. Defaults to False.
        num_pred_layer (int): Number of prediction layers. Defaults to 6.
        as_two_stage (bool): Whether to use two-stage detection. Defaults to False.
        train_cfg (dict, optional): Training config.
        test_cfg (dict, optional): Testing config.
        init_cfg (dict, optional): Initialization config.
    """

    def __init__(self,
                 num_classes: int,
                 embed_dims: int = 256,
                 num_cls_fcs: int = 2,
                 num_reg_fcs: int = 2,
                 loss_cls: Dict = dict(
                     type='CrossEntropyLoss', reduction='mean', loss_weight=1.0),
                 loss_reg: Dict = dict(
                     type='MSELoss', reduction='mean', loss_weight=1.0),
                 cls_loss_weight: float = 1.0,
                 reg_loss_weight: float = 1.0,
                 share_pred_layer: bool = False,
                 num_pred_layer: int = 6,
                 as_two_stage: bool = False,
                 train_cfg: Dict = None,
                 test_cfg: Dict = None,
                 init_cfg: Dict = None) -> None:
        super().__init__(init_cfg=init_cfg)
        self.num_classes = num_classes
        self.embed_dims = embed_dims
        self.num_cls_fcs = num_cls_fcs
        self.num_reg_fcs = num_reg_fcs
        self.cls_loss_weight = cls_loss_weight
        self.reg_loss_weight = reg_loss_weight
        self.share_pred_layer = share_pred_layer
        self.num_pred_layer = num_pred_layer
        self.as_two_stage = as_two_stage

        self.loss_cls = MODELS.build(loss_cls)
        self.loss_reg = MODELS.build(loss_reg)

        self._init_layers()

    def _init_layers(self) -> None:
        """Initialize classification and regression branches."""
        self.activate = nn.ReLU(inplace=True)

        # Classification branch
        self.cls_ffn = FFN(
            embed_dims=self.embed_dims,
            feedforward_channels=self.embed_dims,
            num_fcs=self.num_cls_fcs,
            act_cfg=dict(type='ReLU', inplace=True),
            dropout=0.0,
            add_residual=False)
        self.fc_cls = Linear(self.embed_dims, self.num_classes)

        # Regression branch
        self.reg_ffn = FFN(
            embed_dims=self.embed_dims,
            feedforward_channels=self.embed_dims,
            num_fcs=self.num_reg_fcs,
            act_cfg=dict(type='ReLU', inplace=True),
            dropout=0.0,
            add_residual=False)
        self.fc_reg = Linear(self.embed_dims, 1)

    def forward(self, hidden_states: Tensor) -> Dict[str, Tensor]:
        """Forward decoder features through both heads.

        Args:
            hidden_states (Tensor): Decoder outputs of shape
                (num_layers, bs, num_queries, embed_dims).

        Returns:
            Dict[str, Tensor]: Dictionary containing:
                - cls_logits: Classification logits (num_layers, bs, num_queries, num_classes)
                - reg_scores: Regression scores (num_layers, bs, num_queries, 1)
        """
        # Classification branch
        cls_feats = self.cls_ffn(hidden_states)
        cls_logits = self.fc_cls(self.activate(cls_feats))

        # Regression branch
        reg_feats = self.reg_ffn(hidden_states)
        reg_scores = self.fc_reg(self.activate(reg_feats))

        return dict(cls_logits=cls_logits, reg_scores=reg_scores)

    def _extract_cls_targets(self, batch_data_samples: SampleList,
                             device: torch.device) -> Tensor:
        """Extract classification targets from data samples."""
        targets = []
        for sample in batch_data_samples:
            if hasattr(sample, 'gt_class_label'):
                targets.append(sample.gt_class_label)
            elif hasattr(sample, 'gt_instances') and hasattr(
                    sample.gt_instances, 'class_label'):
                targets.append(sample.gt_instances.class_label)
            else:
                raise KeyError(
                    'gt_class_label not found in data sample. '
                    'Ensure your dataset provides classification labels.')
        return torch.tensor(targets, dtype=torch.long, device=device)

    def _extract_reg_targets(self, batch_data_samples: SampleList,
                             device: torch.device) -> Tensor:
        """Extract regression targets from data samples."""
        targets = []
        for sample in batch_data_samples:
            if hasattr(sample, 'gt_regression_target'):
                targets.append(sample.gt_regression_target)
            elif hasattr(sample, 'gt_instances') and hasattr(
                    sample.gt_instances, 'regression_target'):
                targets.append(sample.gt_instances.regression_target)
            else:
                raise KeyError(
                    'gt_regression_target not found in data sample. '
                    'Ensure your dataset provides regression targets (e.g., BMD).')
        return torch.tensor(targets, dtype=torch.float32,
                            device=device).view(-1, 1)

    def loss(self,
             hidden_states: Tensor,
             batch_data_samples: SampleList,
             references: List[Tensor] = None,
             enc_outputs_class: Tensor = None,
             enc_outputs_coord: Tensor = None,
             **kwargs) -> Dict[str, Tensor]:
        """Compute both classification and regression losses.

        Args:
            hidden_states (Tensor): Decoder outputs,
                shape (num_layers, bs, num_queries, embed_dims).
            batch_data_samples (SampleList): Data samples containing
                both ``gt_class_label`` and ``gt_regression_target``.
            references (list[Tensor], optional): Decoder reference points.
            enc_outputs_class (Tensor, optional): Encoder outputs (unused).
            enc_outputs_coord (Tensor, optional): Encoder outputs (unused).

        Returns:
            dict: Loss dictionary with classification and regression losses.
        """
        cls_targets = self._extract_cls_targets(batch_data_samples,
                                                hidden_states.device)
        reg_targets = self._extract_reg_targets(batch_data_samples,
                                                hidden_states.device)

        outputs = self(hidden_states)
        cls_logits = outputs['cls_logits']
        reg_scores = outputs['reg_scores']

        return self.loss_by_feat(cls_logits, reg_scores, cls_targets,
                                 reg_targets)

    def loss_by_feat(self,
                     all_layers_cls_logits: Tensor,
                     all_layers_reg_scores: Tensor,
                     cls_targets: Tensor,
                     reg_targets: Tensor) -> Dict[str, Tensor]:
        """Compute losses for all decoder layers.

        Args:
            all_layers_cls_logits (Tensor): Classification logits from all layers,
                shape (num_layers, bs, num_queries, num_classes).
            all_layers_reg_scores (Tensor): Regression scores from all layers,
                shape (num_layers, bs, num_queries, 1).
            cls_targets (Tensor): Classification targets, shape (bs,).
            reg_targets (Tensor): Regression targets, shape (bs, 1).

        Returns:
            dict: Dictionary with 'loss_cls', 'loss_reg' and auxiliary losses.
        """
        losses = dict()
        num_layers = all_layers_cls_logits.shape[0]

        # Use last layer outputs for main loss
        final_cls_logits = all_layers_cls_logits[-1]  # (bs, num_queries, num_classes)
        final_reg_scores = all_layers_reg_scores[-1]  # (bs, num_queries, 1)

        # Average over queries (typically num_queries=1 for global prediction)
        final_cls_logits = final_cls_logits.mean(dim=1)  # (bs, num_classes)
        final_reg_scores = final_reg_scores.mean(dim=1)  # (bs, 1)

        # Main losses
        losses['loss_cls'] = self.loss_cls(
            final_cls_logits, cls_targets) * self.cls_loss_weight
        losses['loss_reg'] = self.loss_reg(
            final_reg_scores, reg_targets) * self.reg_loss_weight

        # Auxiliary losses for intermediate decoder layers
        for layer_idx in range(num_layers - 1):
            layer_cls_logits = all_layers_cls_logits[layer_idx].mean(dim=1)
            layer_reg_scores = all_layers_reg_scores[layer_idx].mean(dim=1)

            losses[f'd{layer_idx}.loss_cls'] = self.loss_cls(
                layer_cls_logits, cls_targets) * self.cls_loss_weight
            losses[f'd{layer_idx}.loss_reg'] = self.loss_reg(
                layer_reg_scores, reg_targets) * self.reg_loss_weight

        return losses

    def predict(self,
                hidden_states: Tensor,
                batch_data_samples: SampleList,
                references: List[Tensor] = None,
                rescale: bool = True,
                **kwargs) -> List[InstanceData]:
        """Generate predictions for both tasks.

        Args:
            hidden_states (Tensor): Decoder outputs.
            batch_data_samples (SampleList): Data samples.
            references (list[Tensor], optional): References (unused).
            rescale (bool): Whether to rescale results. Defaults to True.

        Returns:
            List[InstanceData]: Predictions containing:
                - pred_class: Predicted class label
                - pred_class_score: Classification confidence scores
                - pred_regression: Predicted regression value (e.g., BMD)
        """
        outputs = self(hidden_states)
        cls_logits = outputs['cls_logits']
        reg_scores = outputs['reg_scores']

        # Use last layer outputs
        final_cls_logits = cls_logits[-1]  # (bs, num_queries, num_classes)
        final_reg_scores = reg_scores[-1]  # (bs, num_queries, 1)

        # Average over queries
        final_cls_logits = final_cls_logits.mean(dim=1)  # (bs, num_classes)
        final_reg_scores = final_reg_scores.mean(dim=1)  # (bs, 1)

        # Convert to predictions
        cls_probs = torch.softmax(final_cls_logits, dim=-1)
        pred_classes = cls_probs.argmax(dim=-1)
        pred_scores = cls_probs.max(dim=-1)[0]

        results = []
        batch_size = final_cls_logits.shape[0]
        for i in range(batch_size):
            result = InstanceData()
            # Classification outputs
            result.pred_class = pred_classes[i:i + 1]
            result.labels = pred_classes[i:i + 1]  # For compatibility
            result.scores = pred_scores[i:i + 1]  # For compatibility
            # Regression outputs (both names for metric compatibility)
            result.regression_pred = final_reg_scores[i:i + 1]  # For RegressionMetric
            result.bmd_pred = final_reg_scores[i:i + 1]  # Alternative alias
            # Store class probabilities as metainfo (not instance-level)
            result.set_metainfo(dict(pred_class_score=cls_probs[i].cpu().numpy()))
            results.append(result)

        return results
