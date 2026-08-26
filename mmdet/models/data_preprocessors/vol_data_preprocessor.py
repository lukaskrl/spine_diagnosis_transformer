# Copyright (c) OpenMMLab. All rights reserved.
"""3D volume batching and preprocessing.

``stack_batch_3D`` and :class:`VolDataPreprocessor` were previously carried as
local patches to MMEngine (``mmengine.model.utils`` and
``mmengine.model.base_model.data_preprocessor``). They live here instead so this
project runs against an unmodified, pip-installed MMEngine.

:class:`DetDataPreprocessor3D` in ``data_preprocessor.py`` builds on
:class:`VolDataPreprocessor`.
"""
import math
from typing import List, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from mmengine.model import BaseDataPreprocessor
from mmengine.utils import is_seq_of

from mmdet.registry import MODELS


def stack_batch_3D(tensor_list: List[torch.Tensor],
                   pad_size_divisor: int = 1,
                   pad_value: Union[int, float] = 0) -> torch.Tensor:
    """Stack multiple 3D tensors to form a batch and pad each tensor to the max
    shape using right/bottom/back padding mode. If ``pad_size_divisor > 0``,
    add padding to ensure the shape of each dim is divisible by ``pad_size_divisor``.

    Args:
        tensor_list (List[Tensor]): A list of 3D tensors with the same dimensionality.
        pad_size_divisor (int): If ``pad_size_divisor > 0``, add padding
            to ensure the shape of each dim is divisible by
            ``pad_size_divisor``. This is often required by models, with many
            needing dimensions divisible by 32. Defaults to 1.
        pad_value (int, float): The padding value. Defaults to 0.

    Returns:
       Tensor: The batched tensor with appropriate padding.
    """
    assert isinstance(
        tensor_list,
        list), (f'Expected input type to be list, but got {type(tensor_list)}')
    assert tensor_list, '`tensor_list` could not be an empty list'
    assert len({
        tensor.ndim
        for tensor in tensor_list
    }) == 1, (f'Expected the dimensions of all tensors must be the same, '
              f'but got {[tensor.ndim for tensor in tensor_list]}')
    
    # Verify these are actually 3D tensors (channel + 3 spatial dimensions)
    assert tensor_list[0].dim() == 4, (f'Expected 4D tensors (channel + 3 spatial dims), '
                                      f'but got {tensor_list[0].dim()}D tensors')

    dim = tensor_list[0].dim()
    num_volumes = len(tensor_list)
    all_sizes: torch.Tensor = torch.Tensor(
        [tensor.shape for tensor in tensor_list])
    max_sizes = torch.ceil(
        torch.max(all_sizes, dim=0)[0] / pad_size_divisor) * pad_size_divisor
    padded_sizes = max_sizes - all_sizes
    # The first dim normally means channel, which should not be padded.
    padded_sizes[:, 0] = 0
    
    if padded_sizes.sum() == 0:
        return torch.stack(tensor_list)
    
    # For F.pad, the padding format is (D_back, D_front, H_bottom, H_top, W_right, W_left)
    # We need to reverse the spatial dimensions and only pad the "end" of each dimension
    pad = torch.zeros(num_volumes, 2 * dim, dtype=torch.int)
    pad[:, 1::2] = padded_sizes[:, range(dim - 1, -1, -1)]
    
    batch_tensor = []
    for idx, tensor in enumerate(tensor_list):
        batch_tensor.append(
            F.pad(tensor, tuple(pad[idx].tolist()), value=pad_value))
    
    return torch.stack(batch_tensor)


@MODELS.register_module()
class VolDataPreprocessor(BaseDataPreprocessor):
    """Volume pre-processor for normalization and processing of 3D data.

    Accepts the data sampled by the dataloader, and preprocesses it into the
    format of the model input. ``VolDataPreprocessor`` provides the
    basic data pre-processing as follows:

    - Collates and moves data to the target device.
    - Normalizes volume with defined std and mean.
    - Pads inputs to the maximum size of current batch with defined
      ``pad_value``. The padding size can be divisible by a defined
      ``pad_size_divisor``
    - Stack inputs to batch_inputs.

    For ``VolDataPreprocessor``, the dimension of the single inputs must be
    (C, D, H, W).

    Note:
        ``VolDataPreprocessor`` and its subclass is built in the
        constructor of :class:`BaseDataset`.

    Args:
        mean (Sequence[float or int], optional): The pixel mean of volume
            channels. If the length of `mean` is 1, it means all
            channels have the same mean value. If it is not specified, 
            volumes will not be normalized. Defaults None.
        std (Sequence[float or int], optional): The pixel standard deviation of
            volume channels. If the length of `std` is 1,
            it means all channels have the same standard deviation.
            If it is not specified, volumes will not be normalized. Defaults None.
        pad_size_divisor (int): The size of padded volume should be
            divisible by ``pad_size_divisor``. Defaults to 1.
        pad_value (float or int): The padded pixel value. Defaults to 0.
        non_blocking (bool): Whether block current process
            when transferring data to device.

    Note:
        if volumes do not need to be normalized, `std` and `mean` should be
        both set to None, otherwise both of them should be set to a tuple of
        corresponding values.
    """

    def __init__(self,
                 mean: Optional[Sequence[Union[float, int]]] = None,
                 std: Optional[Sequence[Union[float, int]]] = None,
                 pad_size_divisor: int = 1,
                 pad_value: Union[float, int] = 0,
                 non_blocking: Optional[bool] = False):
        super().__init__(non_blocking)
        assert (mean is None) == (std is None), (
            'mean and std should be both None or tuple')
        if mean is not None:
            assert len(mean) == len(std), (  # type: ignore
                f'`mean` and `std` should have the same length, but got {len(mean)} '
                f'and {len(std)}')  # type: ignore
            self._enable_normalize = True
            self.register_buffer('mean',
                                 torch.tensor(mean).view(-1, 1, 1, 1), False)
            self.register_buffer('std',
                                 torch.tensor(std).view(-1, 1, 1, 1), False)
        else:
            self._enable_normalize = False
        self.pad_size_divisor = pad_size_divisor
        self.pad_value = pad_value

    def forward(self, data: dict, training: bool = False) -> Union[dict, list]:
        """Performs normalization and padding based on ``BaseDataPreprocessor``.

        Args:
            data (dict): Data sampled from dataset. If the collate
                function of DataLoader is :obj:`pseudo_collate`, data will be a
                list of dict. If collate function is :obj:`default_collate`,
                data will be a tuple with batch input tensor and list of data
                samples.
            training (bool): Whether to enable training time augmentation. If
                subclasses override this method, they can perform different
                preprocessing strategies for training and testing based on the
                value of ``training``.

        Returns:
            dict or list: Data in the same format as the model input.
        """
        data = self.cast_data(data)  # type: ignore
        _batch_inputs = data['inputs']  # type: ignore
        # Process data with `pseudo_collate`.
        if is_seq_of(_batch_inputs, torch.Tensor):
            batch_inputs = []
            for _batch_input in _batch_inputs:
                # Convert to float
                _batch_input = _batch_input.float()  # type: ignore
                # Normalization.
                if self._enable_normalize:
                    _batch_input = (_batch_input - self.mean) / self.std
                batch_inputs.append(_batch_input)
            # Pad and stack Tensor.

            batch_inputs = stack_batch_3D(batch_inputs, self.pad_size_divisor,
                                        self.pad_value)

        # Process data with `default_collate`.
        elif isinstance(_batch_inputs, torch.Tensor):
            assert _batch_inputs.dim() == 5, (
                'The input of `VolDataPreprocessor` should be a NCDHW tensor '
                'or a list of tensor, but got a tensor with shape: '
                f'{_batch_inputs.shape}')
            # Convert to float
            _batch_inputs = _batch_inputs.float()
            if self._enable_normalize:
                _batch_inputs = (_batch_inputs - self.mean) / self.std
            c, d, h, w = _batch_inputs.shape[1:]
            target_d = math.ceil(
                d / self.pad_size_divisor) * self.pad_size_divisor
            target_h = math.ceil(
                h / self.pad_size_divisor) * self.pad_size_divisor
            target_w = math.ceil(
                w / self.pad_size_divisor) * self.pad_size_divisor
            pad_d = target_d - d
            pad_h = target_h - h
            pad_w = target_w - w
            batch_inputs = F.pad(_batch_inputs, (0, pad_w, 0, pad_h, 0, pad_d),
                                'constant', self.pad_value)
        else:
            raise TypeError('Output of `cast_data` should be a dict of '
                            'list/tuple with inputs and data_samples, '
                            f'but got {type(data)}: {data}')  # type: ignore
        
        data['inputs'] = batch_inputs  # type: ignore
        data.setdefault('data_samples', None)  # type: ignore
        return data  # type: ignore
