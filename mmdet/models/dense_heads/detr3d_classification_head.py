from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import Linear
from mmcv.cnn.bricks.transformer import FFN
from mmengine.model import BaseModule
from mmengine.structures import InstanceData
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import SampleList


@MODELS.register_module()
class DETR3DClassificationHead(BaseModule):
    """Classification head for DETR3D architectures.

    This head mirrors :class:`DETR3DRegressionHead` but replaces the regression
    branch with a classification branch trained against class labels per sample.
    """

    def __init__(self,
                 num_classes: int,
                 embed_dims: int = 256,
                 num_cls_fcs: int = 2,
                 train_cfg: Dict = None,
                 test_cfg: Dict = None,

                 loss_cls: Dict = dict(
                     type='CrossEntropyLoss', reduction='mean', loss_weight=1.0),
                 init_cfg: Dict = None) -> None:
        super().__init__(init_cfg=init_cfg)
        self.num_classes = num_classes
        self.embed_dims = embed_dims
        self.num_cls_fcs = num_cls_fcs
        self.loss_cls = MODELS.build(loss_cls)

        self._init_layers()

    def _init_layers(self) -> None:
        """Initialize classification layers."""
        self.activate = nn.ReLU(inplace=True)
        self.cls_ffn = FFN(
            embed_dims=self.embed_dims,
            feedforward_channels=self.embed_dims,
            num_fcs=self.num_cls_fcs,
            act_cfg=dict(type='ReLU', inplace=True),
            dropout=0.0,
            add_residual=False)
        self.fc_cls = Linear(self.embed_dims, self.num_classes)

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Forward decoder features through classification head.

        Args:
            hidden_states (Tensor): Decoder outputs of shape
                (num_layers, bs, num_queries, embed_dims).

        Returns:
            Tensor: Classification logits per query,
            shape (num_layers, bs, num_queries, num_classes).
        """
        cls_feats = self.cls_ffn(hidden_states)
        cls_logits = self.fc_cls(self.activate(cls_feats))
        return cls_logits

    def loss(self,
             hidden_states: Tensor,
             batch_data_samples: SampleList,
             references: List[Tensor] = None,
             enc_outputs_class: Tensor = None,
             enc_outputs_coord: Tensor = None,
             **kwargs) -> Dict[str, Tensor]:
        """Compute classification losses.

        Args:
            hidden_states (Tensor): Decoder outputs,
                shape (num_layers, bs, num_queries, embed_dims).
            batch_data_samples (SampleList): Data samples containing
                ``gt_class_label`` per image.
            references (list[Tensor], optional): Unused references passed by
                Deformable DETR style transformers. Defaults to None.
            enc_outputs_class (Tensor, optional): Encoder classification logits
                ignored by this head. Defaults to None.
            enc_outputs_coord (Tensor, optional): Encoder coordinates ignored
                by this head. Defaults to None.
            **kwargs: Absorb additional arguments for interface parity.

        Returns:
            dict: Loss dictionary with final and auxiliary losses.
        """
        targets = self._extract_targets(batch_data_samples,
                                        hidden_states.device)
        cls_logits = self(hidden_states)

        return self.loss_by_feat(cls_logits, targets)

    def loss_by_feat(self,
                     all_layers_logits: Tensor,
                     targets: Tensor) -> Dict[str, Tensor]:
        """Classification loss for decoder layers."""
        num_layers = all_layers_logits.shape[0]
        # Average across queries to obtain one prediction per image.
        # Shape: (num_layers, bs, num_queries, num_classes) -> (num_layers, bs, num_classes)
        layer_means = all_layers_logits.mean(dim=2)

        loss_dict: Dict[str, Tensor] = {}

        # Main loss from the last decoder layer
        print(layer_means[-1].shape, targets.shape)
        print(layer_means[-1], targets)
        main_loss = self.loss_cls(layer_means[-1], targets)
        loss_dict['loss'] = main_loss
        loss_dict['loss_cls'] = loss_dict['loss']  # Same reference, not a copy


        # Auxiliary losses from intermediate decoder layers
        for layer_id in range(num_layers - 1):
            aux_loss = self.loss_cls(layer_means[layer_id], targets)
            loss_dict[f'd{layer_id}.loss_cls'] = aux_loss

        return loss_dict

    def predict(self,
                hidden_states: Tensor,
                batch_data_samples: SampleList,
                references: List[Tensor] = None,
                **kwargs) -> List[InstanceData]:
        """Predict classification outputs."""
        cls_logits = self(hidden_states)
        # Average across queries: (num_layers, bs, num_queries, num_classes) -> (bs, num_classes)

        preds = cls_logits[-1].mean(dim=1)

        results: List[InstanceData] = []
        for logits in preds:
            instance = InstanceData()
            # Apply softmax to get probabilities
            pred_class = logits.argmax(dim=-1)
            instance.pred_class = pred_class
            results.append(instance)

        return results

    def _extract_targets(self, batch_data_samples: SampleList,
                         device: torch.device) -> Tensor:
        """Gather ground-truth classification targets."""
        targets: List[Tensor] = []
        for data_sample in batch_data_samples:
            # Try multiple possible attribute names for class label
            gt_label = None
            if hasattr(data_sample, 'gt_class_label'):
                gt_label = data_sample.gt_class_label
            elif hasattr(data_sample, 'gt_label'):
                gt_label = data_sample.gt_label
            elif hasattr(data_sample, 'gt_instances'):
                # If gt_instances exists, try to get label from it
                gt_instances = data_sample.gt_instances
                if hasattr(gt_instances, 'labels') and len(gt_instances.labels) > 0:
                    # Use the first label if multiple exist
                    gt_label = gt_instances.labels[0].item()
            else:
                gt_label = data_sample.metainfo.get('gt_class_label', None)
                if gt_label is None:
                    gt_label = data_sample.metainfo.get('gt_label', None)
            
            if gt_label is None:
                raise AttributeError(
                    'Each data_sample must provide `gt_class_label` or `gt_label` '
                    'for classification. Available attributes: '
                    f'{dir(data_sample)}')
            
            if isinstance(gt_label, Tensor):
                tensor_label = gt_label.to(device=device, dtype=torch.long)
                # If it's a tensor with multiple values, take the first one
                if tensor_label.numel() > 1:
                    tensor_label = tensor_label.flatten()[0]
            else:
                tensor_label = torch.tensor(
                    gt_label, device=device, dtype=torch.long)
                if tensor_label.numel() > 1:
                    tensor_label = tensor_label.flatten()[0]
            
            targets.append(tensor_label)
        return torch.stack(targets, dim=0)

