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
class DETR3DRegressionHead(BaseModule):
    """Regression head for DETR3D architectures.

    This head mirrors :class:`DETR3DHead` but replaces the classification
    branch with a scalar regression branch trained against a single target per
    sample (e.g. bone mineral density).
    """

    def __init__(self,
                 embed_dims: int = 256,
                 num_reg_fcs: int = 2,
                 train_cfg: Dict = None,
                 test_cfg: Dict = None,
                 loss_reg: Dict = dict(
                     type='MSELoss', reduction='mean', loss_weight=1.0),
                 init_cfg: Dict = None) -> None:
        super().__init__(init_cfg=init_cfg)
        self.embed_dims = embed_dims
        self.num_reg_fcs = num_reg_fcs
        self.loss_reg = MODELS.build(loss_reg)

        self._init_layers()

    def _init_layers(self) -> None:
        """Initialize regression layers."""
        self.activate = nn.ReLU(inplace=True)
        self.reg_ffn = FFN(
            embed_dims=self.embed_dims,
            feedforward_channels=self.embed_dims,
            num_fcs=self.num_reg_fcs,
            act_cfg=dict(type='ReLU', inplace=True),
            dropout=0.0,
            add_residual=False)
        self.fc_reg = Linear(self.embed_dims, 1)

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Forward decoder features through regression head.

        Args:
            hidden_states (Tensor): Decoder outputs of shape
                (num_layers, bs, num_queries, embed_dims).

        Returns:
            Tensor: Regression scores per query,
            shape (num_layers, bs, num_queries, 1).
        """
        reg_feats = self.reg_ffn(hidden_states)
        reg_scores = self.fc_reg(self.activate(reg_feats))
        return reg_scores

    def loss(self,
             hidden_states: Tensor,
             batch_data_samples: SampleList,
             references: List[Tensor] = None,
             enc_outputs_class: Tensor = None,
             enc_outputs_coord: Tensor = None,
             **kwargs) -> Dict[str, Tensor]:
        """Compute regression losses.

        Args:
            hidden_states (Tensor): Decoder outputs,
                shape (num_layers, bs, num_queries, embed_dims).
            batch_data_samples (SampleList): Data samples containing
                ``gt_regression_target`` per image.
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
        reg_scores = self(hidden_states)

        return self.loss_by_feat(reg_scores, targets)

    def loss_by_feat(self,
                     all_layers_scores: Tensor,
                     targets: Tensor) -> Dict[str, Tensor]:
        """Regression loss for decoder layers."""
        num_layers = all_layers_scores.shape[0]
        # Average across queries to obtain one prediction per image.
        layer_means = all_layers_scores.mean(dim=2).squeeze(-1)

        loss_dict: Dict[str, Tensor] = {}
        # Main loss from the last decoder layer
        main_loss = self.loss_reg(layer_means[-1], targets)
        # Use the same tensor reference so they're identical
        loss_dict['loss'] = main_loss
        loss_dict['loss_bmd'] = loss_dict['loss']  # Same reference, not a copy

        # Auxiliary losses from intermediate decoder layers
        for layer_id in range(num_layers - 1):
            aux_loss = self.loss_reg(layer_means[layer_id], targets)
            loss_dict[f'd{layer_id}.loss_bmd'] = aux_loss
        return loss_dict

    def predict(self,
                hidden_states: Tensor,
                batch_data_samples: SampleList,
                references: List[Tensor] = None,
                **kwargs) -> List[InstanceData]:
        """Predict scalar regression outputs."""
        reg_scores = self(hidden_states)
        preds = reg_scores[-1].mean(dim=1).squeeze(-1)
        
        results: List[InstanceData] = []
        for value in preds:
            instance = InstanceData()
            instance.regression_pred = value.detach()
            results.append(instance)
        return results

    def _extract_targets(self, batch_data_samples: SampleList,
                         device: torch.device) -> Tensor:
        """Gather ground-truth regression targets."""
        targets: List[Tensor] = []
        for data_sample in batch_data_samples:
            if hasattr(data_sample, 'gt_regression_target'):
                gt_val = data_sample.gt_regression_target
            else:
                gt_val = data_sample.metainfo.get('gt_regression_target', None)
            if gt_val is None:
                raise AttributeError(
                    'Each data_sample must provide `gt_regression_target` for regression.')
            if isinstance(gt_val, Tensor):
                tensor_val = gt_val.to(device=device, dtype=torch.float32)
            else:
                tensor_val = torch.tensor(
                    gt_val, device=device, dtype=torch.float32)
            targets.append(tensor_val.reshape(-1).mean())
        return torch.stack(targets, dim=0)


