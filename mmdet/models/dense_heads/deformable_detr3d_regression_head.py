from typing import Dict, List

from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import SampleList
from .detr3d_regression_head import DETR3DRegressionHead


@MODELS.register_module()
class DeformableDETR3DRegressionHead(DETR3DRegressionHead):
    """Regression head compatible with :class:`DeformableDETR3D`.

    This module reuses the scalar regression logic implemented by
    :class:`DETR3DRegressionHead` while exposing the same interface expected
    by ``Deformable DETR`` style detectors (i.e. it accepts layer-wise query
    references and supports configuration flags such as ``share_pred_layer``).
    """

    def __init__(self,
                 embed_dims: int = 256,
                 num_reg_fcs: int = 2,
                 train_cfg: Dict = None,
                 test_cfg: Dict = None,
                 loss_reg: Dict = dict(
                     type='MSELoss', reduction='mean', loss_weight=1.0),
                 init_cfg: Dict = None,
                 share_pred_layer: bool = False,
                 num_pred_layer: int = 6,
                 as_two_stage: bool = False) -> None:
        self.share_pred_layer = share_pred_layer
        self.num_pred_layer = num_pred_layer
        self.as_two_stage = as_two_stage
        super().__init__(
            embed_dims=embed_dims,
            num_reg_fcs=num_reg_fcs,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            loss_reg=loss_reg,
            init_cfg=init_cfg)

    def forward(self,
                hidden_states: Tensor,
                references: List[Tensor] = None,
                **kwargs) -> Tensor:
        """Forward decoder features through regression head.

        Args:
            hidden_states (Tensor): Decoder outputs of shape
                (num_layers, bs, num_queries, embed_dims).
            references (list[Tensor], optional): Decoder reference points
                produced by deformable attention. They are ignored for scalar
                regression but kept for API parity.
            **kwargs: Absorb extra arguments without functional impact.

        Returns:
            Tensor: Regression scores per query, shape
            (num_layers, bs, num_queries, 1).
        """
        return super().forward(hidden_states)

    def loss(self,
             hidden_states: Tensor,
             batch_data_samples: SampleList,
             references: List[Tensor] = None,
             enc_outputs_class: Tensor = None,
             enc_outputs_coord: Tensor = None,
             **kwargs) -> Dict[str, Tensor]:
        """Compute regression losses with deformable inputs."""
        return super().loss(
            hidden_states=hidden_states,
            batch_data_samples=batch_data_samples,
            references=references,
            enc_outputs_class=enc_outputs_class,
            enc_outputs_coord=enc_outputs_coord,
            **kwargs)

    def predict(self,
                hidden_states: Tensor,
                batch_data_samples: SampleList,
                references: List[Tensor] = None,
                **kwargs):
        """Predict scalar regression outputs."""
        return super().predict(
            hidden_states=hidden_states,
            batch_data_samples=batch_data_samples,
            references=references,
            **kwargs)