from typing import List

import torch

from mmdet.registry import MODELS
from mmdet.structures import SampleList

from .detr3d import DETR3D


@MODELS.register_module()
class DETR3DRegression(DETR3D):
    """DETR3D variant that pairs with regression heads instead of detection."""

    def loss(self, batch_inputs: torch.Tensor,
             batch_data_samples: SampleList):
        """Delegate to regression head loss."""
        img_feats = self.extract_feat(batch_inputs)
        head_inputs_dict = self.forward_transformer(img_feats,
                                                    batch_data_samples)
        if not hasattr(self.bbox_head, 'loss'):
            raise AttributeError(
                'Regression head must implement `loss` when used with DETR3DRegression.'
            )

        return self.bbox_head.loss(
            **head_inputs_dict, batch_data_samples=batch_data_samples)

    def predict(self,
                batch_inputs: torch.Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Collect scalar regression predictions."""
        img_feats = self.extract_feat(batch_inputs)
        head_inputs_dict = self.forward_transformer(img_feats,
                                                    batch_data_samples)

        if not hasattr(self.bbox_head, 'predict'):
            raise AttributeError(
                'Regression head must implement `predict` when used with DETR3DRegression.'
            )

        predictions = self.bbox_head.predict(
            **head_inputs_dict,
            batch_data_samples=batch_data_samples)

        if isinstance(predictions, list):
            for sample, pred in zip(batch_data_samples, predictions):
                sample.pred_instances = pred
        else:
            raise TypeError(
                'Regression head `predict` should return a list of InstanceData.')
        return batch_data_samples
