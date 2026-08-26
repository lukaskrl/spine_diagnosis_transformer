from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import SampleList

from .deformable_detr3d import DeformableDETR3D


@MODELS.register_module()
class DeformableDETR3DRegression(DeformableDETR3D):
    """Deformable DETR3D variant specialized for scalar regression."""

    def _validate_head_has(self, attr: str) -> None:
        if not hasattr(self.bbox_head, attr):
            raise AttributeError(
                f'Regression head must implement `{attr}` when used with '
                f'{self.__class__.__name__}.')

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList):
        """Forward Transformer outputs into regression loss."""
        img_feats = self.extract_feat(batch_inputs)
        head_inputs_dict = self.forward_transformer(img_feats,
                                                    batch_data_samples)
        self._validate_head_has('loss')
        return self.bbox_head.loss(
            **head_inputs_dict, batch_data_samples=batch_data_samples)

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Generate scalar predictions via regression head."""
        img_feats = self.extract_feat(batch_inputs)
        head_inputs_dict = self.forward_transformer(img_feats,
                                                    batch_data_samples)
        self._validate_head_has('predict')
        predictions = self.bbox_head.predict(
            **head_inputs_dict,
            batch_data_samples=batch_data_samples,
            rescale=rescale)

        if isinstance(predictions, list):
            for sample, pred in zip(batch_data_samples, predictions):
                sample.pred_instances = pred
        else:
            raise TypeError('Regression head `predict` should return a list '
                            'of InstanceData.')
        return batch_data_samples

