# Copyright (c) OpenMMLab. All rights reserved.
import copy
import inspect
import math
import warnings
from typing import List, Optional, Sequence, Tuple, Union

import torch
import cv2
import mmcv
import numpy as np
from mmcv.image import imresize
from mmcv.image.geometric import _scale_size
from mmcv.transforms import BaseTransform
from mmcv.transforms import Pad as MMCV_Pad
from mmcv.transforms import RandomFlip as MMCV_RandomFlip
from mmcv.transforms import Resize as MMCV_Resize
from mmcv.transforms.utils import avoid_cache_randomness, cache_randomness
from mmengine.dataset import BaseDataset
from mmengine.utils import is_str
from numpy import random

from mmdet.registry import TRANSFORMS
from mmdet.structures.bbox import HorizontalBoxes, autocast_box_type
from mmdet.structures.mask import BitmapMasks, PolygonMasks
from mmdet.utils import log_img_scale
import SimpleITK as sitk
from skimage.transform import resize
from scipy.ndimage import rotate as scipy_rotate

from monai.transforms import Compose as MonaiCompose
import monai

try:
    from imagecorruptions import corrupt
except ImportError:
    corrupt = None

try:
    import albumentations
    from albumentations import Compose
except ImportError:
    albumentations = None
    Compose = None

Number = Union[int, float]

@TRANSFORMS.register_module()
class Resize3D(BaseTransform):
    """Resize 3D images & bbox & seg & keypoints.

    This transform resizes the input 3D image according to ``scale`` or
    ``scale_factor``. Bboxes, segmentation maps, and keypoints are resized 
    with the same scale factor.

    Required Keys:
    - img
    - gt_bboxes (optional)
    - gt_seg_map (optional)
    - gt_keypoints (optional)

    Modified Keys:
    - img
    - gt_bboxes
    - gt_seg_map
    - gt_keypoints
    - img_shape

    Added Keys:
    - scale
    - scale_factor
    - keep_ratio

    Args:
        scale (tuple[int, int, int]): Desired output size (D, H, W).
            Defaults to None.
        scale_factor (tuple[float, float, float]): Scaling factors for 
            each dimension. Defaults to None.
        keep_ratio (bool): Whether to keep the aspect ratio when resizing.
            Defaults to False.
        clip_object_border (bool): Whether to clip objects that exceed
            image boundaries. Defaults to True.
        interpolation (str): Interpolation method, "trilinear" for 3D images.
            Defaults to 'trilinear'.
    """

    def __init__(self,
                 scale: Optional[Tuple[int, int, int]] = None,
                 scale_factor: Optional[Tuple[float, float, float]] = None,
                 keep_ratio: bool = False,
                 clip_object_border: bool = True,
                 interpolation: str = 'trilinear') -> None:
        assert scale is not None or scale_factor is not None, (
            '`scale` and `scale_factor` cannot both be `None`')

        self.scale = scale
        self.scale_factor = scale_factor
        self.keep_ratio = keep_ratio
        self.clip_object_border = clip_object_border
        self.interpolation = interpolation

    def _resize_img(self, results: dict) -> None:
        """Resize 3D images with ``results['scale']``."""
        if results.get('img', None) is not None:
            img = results['img']  # Expected shape: (D, H, W, C) or (D, H, W)
            depth, height, width = img.shape[:3]
            target_depth, target_height, target_width = results['scale']
            
            # Make a contiguous copy of the image to avoid negative stride issues
            if not img.flags.contiguous:
                img = np.ascontiguousarray(img)
            
            # get image from channel
            if len(img.shape) > 3:  # Has channel dimension
                img_tensor = img[:, :, :, 0].copy()  # Make a copy to ensure contiguity
            else:
                img_tensor = img.copy()  # Make a copy to ensure contiguity
                
            img_tensor = torch.tensor(img_tensor).unsqueeze(0).unsqueeze(0).float()
            
            if self.keep_ratio:
                scale_factors = [target_depth / depth, target_height / height, target_width / width]
                new_shape = [int(depth * scale_factors[0]), int(height * scale_factors[1]), int(width * scale_factors[2])]
            else:
                new_shape = [target_depth, target_height, target_width]
            
            img_resized = torch.nn.functional.interpolate(img_tensor, size=new_shape, mode=self.interpolation, align_corners=False)
            img_resized = img_resized.squeeze(0).squeeze(0).numpy()
            
            d_scale, h_scale, w_scale = new_shape[0] / depth, new_shape[1] / height, new_shape[2] / width
            
            # Ensure the output has the same number of dimensions as input
            if len(img.shape) > 3:  # Has channel dimension
                img_resized = img_resized[:, :, :, np.newaxis]

            results['img'] = img_resized
            results['img_shape'] = img_resized.shape[:3]
            results['scale_factor'] = (w_scale, h_scale, d_scale)
            results['keep_ratio'] = self.keep_ratio

    def _resize_bboxes(self, results: dict) -> None:
        """Resize 3D bounding boxes (x, y, z, x_max, y_max, z_max)."""
        if results.get('gt_bboxes', None) is not None:
            results['gt_bboxes'].rescale_(results['scale_factor'])
            if self.clip_object_border:
                results['gt_bboxes'].clip_(results['img_shape'])

    def _resize_seg(self, results: dict) -> None:
        """Resize 3D segmentation maps."""
        if results.get('gt_seg_map') is not None:
            seg_map = results['gt_seg_map']
            
            # Make a contiguous copy to avoid negative stride issues
            if not seg_map.flags.contiguous:
                seg_map = np.ascontiguousarray(seg_map)
                
            has_channels = len(seg_map.shape) > 3
            
            if has_channels:
                seg_map = seg_map[:, :, :, 0].copy()  # Make a copy to ensure contiguity
            
            new_shape = results['scale']
            
            seg_tensor = torch.tensor(seg_map).unsqueeze(0).unsqueeze(0).float()
            seg_resized = torch.nn.functional.interpolate(
                seg_tensor,
                size=new_shape,
                mode='nearest'  # Nearest neighbor for segmentation
            ).squeeze().numpy()
            
            if has_channels:
                seg_resized = seg_resized[:, :, :, np.newaxis]
                
            results['gt_seg_map'] = seg_resized

    def _resize_keypoints(self, results: dict) -> None:
        """Resize 3D keypoints (x, y, z)."""
        if results.get('gt_keypoints') is not None:
            keypoints = results['gt_keypoints']
            scale_factors = np.array(results['scale_factor'])

            keypoints[:, :, :3] *= scale_factors  # Scale (x, y, z)

            if self.clip_object_border:
                D, H, W = results['img_shape']
                keypoints[:, :, 0] = np.clip(keypoints[:, :, 0], 0, W)  # x
                keypoints[:, :, 1] = np.clip(keypoints[:, :, 1], 0, H)  # y
                keypoints[:, :, 2] = np.clip(keypoints[:, :, 2], 0, D)  # z

            results['gt_keypoints'] = keypoints

    def transform(self, results: dict) -> dict:
        """Transform function to resize 3D images, bboxes, segmentation maps, and keypoints.

        Args:
            results (dict): Result dict from loading pipeline.

        Returns:
            dict: Updated result dict with resized elements.
        """
        if self.scale:
            results['scale'] = self.scale
        else:
            img_shape = results['img'].shape  # (D, H, W)
            results['scale'] = _scale_size(img_shape[::-1], self.scale_factor)

        self._resize_img(results)
        self._resize_bboxes(results)
        self._resize_seg(results)
        self._resize_keypoints(results)

        return results

    def __repr__(self):
        return (f'{self.__class__.__name__}(scale={self.scale}, '
                f'scale_factor={self.scale_factor}, '
                f'keep_ratio={self.keep_ratio}, '
                f'clip_object_border={self.clip_object_border}, '
                f'interpolation={self.interpolation})')


@TRANSFORMS.register_module()
class RandomFlip3D(BaseTransform):
    """Flip the 3D image & bbox & keypoints.

    This transform flips the input 3D image along specified axes with
    given probabilities. Bboxes and keypoints are flipped accordingly.

    Required Keys:
    - img
    - gt_bboxes (optional)
    - gt_keypoints (optional)

    Modified Keys:
    - img
    - gt_bboxes
    - gt_keypoints

    Added Keys:
    - flip
    - flip_direction
    - homography_matrix

    Args:
        prob (float | list[float], optional): The flipping probability.
            Defaults to 0.5.
        direction(str | list[str]): The flipping direction. Options are
            'x', 'y', 'z'. If input is a list, the length must equal ``prob``
            if ``prob`` is a list. Each element in ``prob`` indicates the flip
            probability of corresponding direction. Defaults to 'x'.
    """

    def __init__(self,
                 prob: Union[float, List[float]] = 0.5,
                 direction: Union[str, List[str]] = ['x', 'y', 'z']) -> None:
        self.prob = prob
        self.direction = direction

        if isinstance(prob, list):
            assert isinstance(direction, list)
            assert len(prob) == len(direction)
            for p in prob:
                assert 0 <= p <= 1
        elif isinstance(prob, float):
            assert 0 <= prob <= 1
        else:
            raise ValueError(f'probs must be float or list of float, but got {type(prob)}')

        directions = ['x', 'y', 'z']
        if isinstance(direction, list):
            for d in direction:
                assert d in directions
        else:
            assert direction in directions


    def _flip_3d_image(self, results: dict) -> np.ndarray:
        """Flip a 3D image along the specified axis.
        
        Args:
            img (numpy.ndarray): 3D image array with shape (D, H, W, C) or (D, H, W)
            axis (str): Axis along which to flip the image. Options are 'x', 'y', 'z'.
        
        Returns:
            numpy.ndarray: Flipped image.
        """
        img = results['img']
        axis = results['flip_direction']

        # Make a contiguous copy if needed to avoid negative stride issues
        if not img.flags.contiguous:
            img = np.ascontiguousarray(img)
        
        if axis == 'x':
            # Flip along x-axis (left-right)
            flipped = np.flip(img, axis=2).copy()  # Use .copy() to ensure contiguity
        elif axis == 'y':
            # Flip along y-axis (up-down)
            flipped = np.flip(img, axis=1).copy()  # Use .copy() to ensure contiguity
        elif axis == 'z':
            # Flip along z-axis (front-back)
            flipped = np.flip(img, axis=0).copy()  # Use .copy() to ensure contiguity
        else:
            raise ValueError(f"Unsupported flip axis: {axis}. Options are 'x', 'y', 'z'.")
            
        return flipped

    def _record_homography_matrix(self, results: dict) -> None:
        """Record the homography matrix for the RandomFlip3D."""
        cur_dir = results['flip_direction']
        d, h, w = results['img'].shape[:3]

        if cur_dir == 'x':
            # Flip along x-axis (left-right)
            homography_matrix = np.array([[-1, 0, 0, w], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                                         dtype=np.float32)
        elif cur_dir == 'y':
            # Flip along y-axis (up-down)
            homography_matrix = np.array([[1, 0, 0, 0], [0, -1, 0, h], [0, 0, 1, 0], [0, 0, 0, 1]],
                                         dtype=np.float32)
        elif cur_dir == 'z':
            # Flip along z-axis (front-back)
            homography_matrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, d], [0, 0, 0, 1]],
                                         dtype=np.float32)
        else:
            homography_matrix = np.eye(4, dtype=np.float32)

        if results.get('homography_matrix', None) is None:
            results['homography_matrix'] = homography_matrix
        else:
            results['homography_matrix'] = homography_matrix @ results[
                'homography_matrix']

    def _flip_bboxes(self, results: dict) -> None:
        """Flip 3D bounding boxes."""
        if results.get('gt_bboxes', None) is not None:
            img_shape = results['img'].shape[:3]
            results['gt_bboxes'].flip_(img_shape, results['flip_direction'])



    def transform(self, results: dict) -> dict:
        """Transform function to flip 3D images, bboxes, and keypoints.

        Args:
            results (dict): Result dict from loading pipeline.

        Returns:
            dict: Updated result dict with flipped elements.
        """
        if np.random.rand() < self.prob:
        # Choose one direction randomly from the available directions
            if isinstance(self.direction, list):
                cur_dir = np.random.choice(self.direction)
            else:
                cur_dir = self.direction
                
            results['flip'] = True
            results['flip_direction'] = cur_dir
            
            # flip image
            results['img'] = self._flip_3d_image(results)
            
            # flip bboxes
            self._flip_bboxes(results)
            
            # record homography matrix
            self._record_homography_matrix(results)
        else:
            results['flip'] = False
            results['flip_direction'] = None


        return results

    def __repr__(self):
        return (f'{self.__class__.__name__}('
                f'prob={self.prob}, direction={self.direction})')
    

@TRANSFORMS.register_module()
class Spacing3D(BaseTransform):
    """Adjust the spacing of 3D images & bbox & seg & keypoints.

    This transform resizes the input 3D image according to a target spacing value.
    Bboxes, segmentation maps, and keypoints are resized with the corresponding
    scale factors calculated from the spacing change.

    Required Keys:
    - img
    - spacing (current spacing as tuple[float, float, float] for (x, y, z))
    - gt_bboxes (optional)
    - gt_seg_map (optional)
    - gt_keypoints (optional)

    Modified Keys:
    - img
    - gt_bboxes
    - gt_seg_map
    - gt_keypoints
    - img_shape
    - spacing

    Added Keys:
    - scale
    - scale_factor
    - original_spacing

    Args:
        target_spacing (tuple[float, float, float]): Desired output spacing (x, y, z).
            Defaults to (1.0, 1.0, 1.0).
        clip_object_border (bool): Whether to clip objects that exceed
            image boundaries. Defaults to True.
        interpolation (str): Interpolation method, "trilinear" for 3D images.
            Defaults to 'trilinear'.
    """

    def __init__(self,
                 target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                 clip_object_border: bool = True,
                 interpolation: str = 'trilinear') -> None:
        self.target_spacing = target_spacing
        self.clip_object_border = clip_object_border
        self.interpolation = interpolation

    def _calculate_scale(self, results: dict) -> None:
        """Calculate scale factors based on current and target spacing."""
        if 'spacing' not in results:
            raise KeyError("Input data must contain 'spacing' key with current voxel spacing (x, y, z)")
        
        # Store original spacing for reference
        results['original_spacing'] = results['spacing']
        
        # Calculate scale factors: current_size * current_spacing = new_size * target_spacing
        # So, new_size = current_size * current_spacing / target_spacing
        current_spacing = results['spacing']
        scale_factors = [curr / target for curr, target in zip(current_spacing, self.target_spacing)]
        
        # Scale factors for [width, height, depth]
        results['scale_factor'] = (scale_factors[0], scale_factors[1], scale_factors[2])
        
        # Calculate new dimensions
        img_shape = results['img'].shape[:3]  # (D, H, W)
        depth, height, width = img_shape
        
        new_depth = int(depth * scale_factors[2])
        new_height = int(height * scale_factors[1])
        new_width = int(width * scale_factors[0])
        
        results['scale'] = (new_depth, new_height, new_width)

    def _resize_img(self, results: dict) -> None:
        """Resize 3D images with ``results['scale']``."""
        if results.get('img', None) is not None:
            img = results['img']  # Expected shape: (D, H, W, C) or (D, H, W)
            new_shape = results['scale']
            
            # Make a contiguous copy of the image to avoid negative stride issues
            if not img.flags.contiguous:
                img = np.ascontiguousarray(img)
            
            # get image from channel
            has_channels = len(img.shape) > 3
            if has_channels:
                channels = img.shape[3]
                img_resized = np.zeros((new_shape[0], new_shape[1], new_shape[2], channels), dtype=img.dtype)
                
                for c in range(channels):
                    img_tensor = img[:, :, :, c].copy()  # Make a copy to ensure contiguity
                    img_tensor = torch.tensor(img_tensor).unsqueeze(0).unsqueeze(0).float()
                    
                    img_c_resized = torch.nn.functional.interpolate(
                        img_tensor, 
                        size=new_shape, 
                        mode=self.interpolation, 
                        align_corners=False
                    )
                    img_resized[:, :, :, c] = img_c_resized.squeeze(0).squeeze(0).numpy()
            else:
                img_tensor = torch.tensor(img.copy()).unsqueeze(0).unsqueeze(0).float()
                img_resized = torch.nn.functional.interpolate(
                    img_tensor, 
                    size=new_shape, 
                    mode=self.interpolation, 
                    align_corners=False
                )
                img_resized = img_resized.squeeze(0).squeeze(0).numpy()
                if len(img.shape) == 3 and len(img_resized.shape) == 3:
                    img_resized = img_resized[:, :, :, np.newaxis]
            
            results['img'] = img_resized
            results['img_shape'] = img_resized.shape[:3]
            results['spacing'] = self.target_spacing

    def _resize_bboxes(self, results: dict) -> None:
        """Resize 3D bounding boxes (x, y, z, x_max, y_max, z_max)."""
        if results.get('gt_bboxes', None) is not None:
            results['gt_bboxes'].rescale_(results['scale_factor'])
            if self.clip_object_border:
                results['gt_bboxes'].clip_(results['img_shape'])

    def _resize_seg(self, results: dict) -> None:
        """Resize 3D segmentation maps."""
        if results.get('gt_seg_map') is not None:
            seg_map = results['gt_seg_map']
            
            # Make a contiguous copy to avoid negative stride issues
            if not seg_map.flags.contiguous:
                seg_map = np.ascontiguousarray(seg_map)
                
            has_channels = len(seg_map.shape) > 3
            
            if has_channels:
                seg_map = seg_map[:, :, :, 0].copy()  # Make a copy to ensure contiguity
            
            new_shape = results['scale']
            
            seg_tensor = torch.tensor(seg_map).unsqueeze(0).unsqueeze(0).float()
            seg_resized = torch.nn.functional.interpolate(
                seg_tensor,
                size=new_shape,
                mode='nearest'  # Nearest neighbor for segmentation
            ).squeeze().numpy()
            
            if has_channels:
                seg_resized = seg_resized[:, :, :, np.newaxis]
                
            results['gt_seg_map'] = seg_resized

    def _resize_keypoints(self, results: dict) -> None:
        """Resize 3D keypoints (x, y, z)."""
        if results.get('gt_keypoints') is not None:
            keypoints = results['gt_keypoints']
            scale_factors = np.array(results['scale_factor'])

            # Apply scaling to x, y, z coordinates
            keypoints[:, :, 0] *= scale_factors[0]  # x
            keypoints[:, :, 1] *= scale_factors[1]  # y
            keypoints[:, :, 2] *= scale_factors[2]  # z

            if self.clip_object_border:
                D, H, W = results['img_shape']
                keypoints[:, :, 0] = np.clip(keypoints[:, :, 0], 0, W)  # x
                keypoints[:, :, 1] = np.clip(keypoints[:, :, 1], 0, H)  # y
                keypoints[:, :, 2] = np.clip(keypoints[:, :, 2], 0, D)  # z

            results['gt_keypoints'] = keypoints

    def transform(self, results: dict) -> dict:
        """Transform function to adjust 3D images, bboxes, segmentation maps, 
        and keypoints to match target spacing.

        Args:
            results (dict): Result dict from loading pipeline.

        Returns:
            dict: Updated result dict with spacing-adjusted elements.
        """
        # Calculate appropriate scale factors based on spacing
        self._calculate_scale(results)
        
        # Apply to all data
        self._resize_img(results)
        self._resize_bboxes(results)
        self._resize_seg(results)
        self._resize_keypoints(results)

        return results

    def __repr__(self):
        return (f'{self.__class__.__name__}('
                f'target_spacing={self.target_spacing}, '
                f'clip_object_border={self.clip_object_border}, '
                f'interpolation={self.interpolation})')
    




@TRANSFORMS.register_module()
class Normalize3D(BaseTransform):
    """Normalize the 3D image intensity values to a specified range.

    This transform normalizes the input 3D image pixel values to be within
    a defined range, typically [0, 1] or [-1, 1]. It can optionally
    clip background values (pixels below a threshold) to the minimum
    value of the target range before normalizing the foreground pixels.

    Required Keys:
        - img (expects np.ndarray)

    Modified Keys:
        - img

    Added Keys:
        None

    Args:
        min_val (float): The minimum value of the target normalization range.
            Defaults to 0.0.
        max_val (float): The maximum value of the target normalization range.
            Defaults to 1.0.
        clip_background (bool): Whether to clip background pixels before
            normalizing the foreground. If True, pixels with intensity less
            than ``bg_threshold`` are set to ``min_val``, and only the
            remaining (foreground) pixels are used to determine the scaling
            for normalization. Defaults to False.
        bg_threshold (float): The percentile threshold below which pixels are
            considered background (0.0 to 1.0). Only used if ``clip_background`` is True.
            For example, 0.01 means the bottom 1% of pixel values will be clipped.
            Defaults to 0.0.
        img_key (str): The key in the results dictionary storing the image.
            Defaults to 'img'.
    """

    def __init__(self,
                 min_val: float = 0.0,
                 max_val: float = 1.0,
                 clip_background: bool = False,
                 bg_threshold: float = 0.01,
                 img_key: str = 'img') -> None:

        if not isinstance(min_val, (float, int)):
            raise TypeError(f'min_val must be a float or int, '
                            f'but got {type(min_val)}')
        if not isinstance(max_val, (float, int)):
            raise TypeError(f'max_val must be a float or int, '
                            f'but got {type(max_val)}')
        if max_val <= min_val:
            raise ValueError(f'max_val ({max_val}) must be greater '
                             f'than min_val ({min_val})')

        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.clip_background = clip_background
        self.bg_threshold = float(bg_threshold)
        self.img_key = img_key

    def transform(self, results: dict) -> dict:
        """Apply the normalization transformation.

        Args:
            results (dict): Result dict containing the image data.

        Returns:
            dict: The result dict with the image normalized.
        """
        if self.img_key not in results:
            raise KeyError(f"'{self.img_key}' not found in results dictionary.")

        img = results[self.img_key]

        if not isinstance(img, np.ndarray):
            raise TypeError(f"Image must be a numpy array, "
                            f"but got {type(img)}")

        # Ensure image is float type for calculations
        img = img.astype(np.float32, copy=False) # Modify in-place if possible

        target_range = self.max_val - self.min_val

        if self.clip_background:
            # Calculate percentile threshold
            percentile_threshold = np.percentile(img, self.bg_threshold * 100)
            
            # Clip background pixels to min_val before normalization
            img_clipped = img.copy()
            img_clipped[img <= percentile_threshold] = self.min_val
            
            # Calculate range only from foreground pixels (above percentile threshold)
            foreground_mask = img > percentile_threshold
            if np.any(foreground_mask):
                current_min = np.min(img[foreground_mask])
                current_max = np.max(img[foreground_mask])
                current_range = current_max - current_min
                
                if current_range > np.finfo(np.float32).eps:
                    # Normalize only foreground pixels
                    img_clipped[foreground_mask] = ((img[foreground_mask] - current_min) / current_range) * target_range + self.min_val
                else:
                    # If foreground range is zero, set foreground to max_val
                    img_clipped[foreground_mask] = self.max_val
            else:
                # If no foreground pixels, set all to min_val
                img_clipped = np.full_like(img, self.min_val, dtype=np.float32)
            
            img = img_clipped
        else:
            # Normalize the entire image (original behavior)
            current_min = np.min(img)
            current_max = np.max(img)
            current_range = current_max - current_min

            if current_range > np.finfo(np.float32).eps: # Avoid division by zero/very small numbers
                img = ((img - current_min) / current_range) * target_range + self.min_val
            else:
                # If range is zero (constant value), set all pixels to min_val
                img = np.full_like(img, self.min_val, dtype=np.float32)

        results[self.img_key] = img
        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(min_val={self.min_val}, '
        repr_str += f'max_val={self.max_val}, '
        repr_str += f'clip_background={self.clip_background}, '
        repr_str += f'bg_threshold={self.bg_threshold}, '
        repr_str += f"img_key='{self.img_key}')"
        return repr_str

@TRANSFORMS.register_module()
class RandomAffine3D(BaseTransform):
    """Random affine transform data augmentation for 3D volumetric images.

    This operation randomly generates affine transform matrix which including
    rotation, translation, shear and scaling transforms in 3D space.

    Required Keys:
    - img (3D volumetric image)
    - gt_bboxes (optional)
    - gt_seg_map (optional)
    - gt_keypoints (optional)

    Modified Keys:
    - img
    - img_shape
    - gt_bboxes (optional)
    - gt_seg_map (optional)
    - gt_keypoints (optional)

    Args:
        max_rotate_degree (tuple[float]): Maximum degrees of rotation transform
            for each axis (x, y, z). Defaults to (10.0, 10.0, 10.0).
        max_translate_ratio (tuple[float]): Maximum ratio of translation for
            each axis (x, y, z). Defaults to (0.1, 0.1, 0.1).
        scaling_ratio_range (tuple[float]): Min and max ratio of scaling
            transform. Defaults to (0.5, 1.5).
        max_shear_degree (tuple[float]): Maximum degrees of shear transform
            for each axis (x, y, z). Defaults to (2.0, 2.0, 2.0).
        border (tuple[int]): Distance from width, height, and depth sides of
            input image to adjust output shape. Defaults to (0, 0, 0).
        border_val (float): Border padding value. Defaults to 0.
        bbox_clip_border (bool): Whether to clip the objects outside the
            border of the image. Defaults to True.
    """

    def __init__(self,
                 max_rotate_degree: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                 max_translate_ratio: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                 scaling_ratio_range: Tuple[float, float] = (1, 1),
                 max_shear_degree: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                 border: Tuple[int, int, int] = (0, 0, 0),
                 border_val: float = 0,
                 bbox_clip_border: bool = True) -> None:
        assert all(0 <= ratio <= 1 for ratio in max_translate_ratio)
        assert scaling_ratio_range[0] <= scaling_ratio_range[1]
        assert scaling_ratio_range[0] > 0
        
        self.max_rotate_degree = max_rotate_degree
        self.max_translate_ratio = max_translate_ratio
        self.scaling_ratio_range = scaling_ratio_range
        self.max_shear_degree = max_shear_degree
        self.border = border
        self.border_val = border_val
        self.bbox_clip_border = bbox_clip_border
        
        # Pre-define tensors for faster computation
        self.device = torch.device('cpu')
        self.identity = torch.eye(4, device=self.device)

    @cache_randomness
    def _get_random_affine_params(self):
        """Generate random affine transformation parameters."""
        # Rotation

        rotation_x = random.uniform(-self.max_rotate_degree[0], self.max_rotate_degree[0])
        rotation_y = random.uniform(-self.max_rotate_degree[1], self.max_rotate_degree[1])
        rotation_z = random.uniform(-self.max_rotate_degree[2], self.max_rotate_degree[2])    
        # rotation_y = 20
        # Scalin
        scaling_ratio = random.uniform(self.scaling_ratio_range[0], self.scaling_ratio_range[1])
        
        # Shear
        shear_x = random.uniform(-self.max_shear_degree[0], self.max_shear_degree[0])
        shear_y = random.uniform(-self.max_shear_degree[1], self.max_shear_degree[1])
        shear_z = random.uniform(-self.max_shear_degree[2], self.max_shear_degree[2])
        
        # Translation (will be applied after computing image dimensions)
        trans_ratio_x = random.uniform(-self.max_translate_ratio[0], self.max_translate_ratio[0])
        trans_ratio_y = random.uniform(-self.max_translate_ratio[1], self.max_translate_ratio[1])
        trans_ratio_z = random.uniform(-self.max_translate_ratio[2], self.max_translate_ratio[2])
        
        return {
            'rotation': (rotation_x, rotation_y, rotation_z),
            'scaling': scaling_ratio,
            'shear': (shear_x, shear_y, shear_z),
            'translation_ratio': (trans_ratio_x, trans_ratio_y, trans_ratio_z)
        }

    def _get_affine_matrix(self, params, depth, height, width):
        """Generate affine matrix using PyTorch for GPU acceleration."""
        # Move calculations to GPU
        device = self.device
        
        # Convert degrees to radians
        rx, ry, rz = [math.radians(r) for r in params['rotation']]
        
        # Rotation matrices
        Rx = torch.tensor([
            [1, 0, 0, 0],
            [0, torch.cos(torch.tensor(rx)), -torch.sin(torch.tensor(rx)), 0],
            [0, torch.sin(torch.tensor(rx)), torch.cos(torch.tensor(rx)), 0],
            [0, 0, 0, 1]
        ], device=device, dtype=torch.float32)

        
        Ry = torch.tensor([
            [torch.cos(torch.tensor(ry)), 0, torch.sin(torch.tensor(ry)), 0],
            [0, 1, 0, 0],
            [-torch.sin(torch.tensor(ry)), 0, torch.cos(torch.tensor(ry)), 0],
            [0, 0, 0, 1]
        ], device=device, dtype=torch.float32)
        
        Rz = torch.tensor([
            [torch.cos(torch.tensor(rz)), -torch.sin(torch.tensor(rz)), 0, 0],
            [torch.sin(torch.tensor(rz)), torch.cos(torch.tensor(rz)), 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], device=device, dtype=torch.float32)
        
        rotation_matrix = Rz @ Ry @ Rx
        
        # Scaling matrix
        scale = params['scaling']
        scaling_matrix = torch.tensor([
            [scale, 0, 0, 0],
            [0, scale, 0, 0],
            [0, 0, scale, 0],
            [0, 0, 0, 1]
        ], device=device, dtype=torch.float32)
        
        # Shear matrix
        sx, sy, sz = [math.radians(s) for s in params['shear']]
        shear_matrix = torch.tensor([
            [1, torch.tan(torch.tensor(sx)), torch.tan(torch.tensor(sz)), 0],
            [torch.tan(torch.tensor(sx)), 1, torch.tan(torch.tensor(sy)), 0],
            [torch.tan(torch.tensor(sz)), torch.tan(torch.tensor(sy)), 1, 0],
            [0, 0, 0, 1]
        ], device=device, dtype=torch.float32)
        
        # Translation
        tx = params['translation_ratio'][0] * width
        ty = params['translation_ratio'][1] * height
        tz = params['translation_ratio'][2] * depth
        
        translation_matrix = torch.tensor([
            [1, 0, 0, tx],
            [0, 1, 0, ty],
            [0, 0, 1, tz],
            [0, 0, 0, 1]
        ], device=device, dtype=torch.float32)
        
        # Combine transformations
        warp_matrix = translation_matrix @ shear_matrix @ rotation_matrix @ scaling_matrix
        
        return warp_matrix

    def transform(self, results: dict) -> dict:
        img = results['img']
        depth = img.shape[0] + self.border[2] * 2
        height = img.shape[1] + self.border[1] * 2
        width = img.shape[2] + self.border[0] * 2
        
        # Get random parameters
        params = self._get_random_affine_params()
        
        # Get affine matrix
        warp_matrix = self._get_affine_matrix(params, depth, height, width)
        # Move image to GPU and prepare for transformation
        # Handle the tensor input correctly based on your input format
        if len(img.shape) == 3:  # D,H,W
            img_tensor = torch.tensor(img, device=self.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        elif len(img.shape) == 4:  # D,H,W,C
            img_tensor = torch.tensor(img, device=self.device, dtype=torch.float32).permute(3, 0, 1, 2).unsqueeze(0)
        
        # Extract 3x4 affine matrix and normalize translation for grid_sample
        grid_transform = warp_matrix[:3, :].clone()
        
        # Create affine grid directly for 5D tensor [B,C,D,H,W]
        grid_transform = grid_transform.unsqueeze(0)
        
        # Already normalized to account for PyTorch's [-1,1] coordinate system
        grid_transform[:, 0, 3] = grid_transform[:, 0, 3] * 2 / width  # x translation
        grid_transform[:, 1, 3] = grid_transform[:, 1, 3] * 2 / height  # y translation
        grid_transform[:, 2, 3] = grid_transform[:, 2, 3] * 2 / depth   # z translation


        # Create sampling grid
        grid = torch.nn.functional.affine_grid(
            grid_transform[:, :3, :],  # Use top 3x4 portion of the matrix
            [1, img_tensor.size(1), depth, height, width],
            align_corners=False
        )
        
        # Apply grid sampling
        img_transformed = torch.nn.functional.grid_sample(
            img_tensor,
            grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False
        )
        
        # Convert back to original format and move back to CPU
        if len(img.shape) == 3:  # D,H,W
            results['img'] = img_transformed.squeeze(0).squeeze(0).cpu().numpy()
        elif len(img.shape) == 4:  # D,H,W,C
            results['img'] = img_transformed.squeeze(0).permute(1, 2, 3, 0).cpu().numpy()
        
        results['img_shape'] = results['img'].shape[:3]
        
        # Transform bboxes if they exist
        if 'gt_bboxes' in results and len(results['gt_bboxes']) > 0:
            # Move warp_matrix to CPU for bbox transformation
            warp_matrix_cpu = warp_matrix.cpu().numpy()
            inv_warp_matrix = np.linalg.inv(warp_matrix_cpu)
            
            bboxes = results['gt_bboxes']
            
            bboxes.project_(inv_warp_matrix, results['img_shape'])
            

                
            # Remove outside bboxes
            valid_index = bboxes.is_inside(results['img_shape']).numpy()
            results['gt_bboxes'] = bboxes[valid_index]
            
            if 'gt_bboxes_labels' in results:
                results['gt_bboxes_labels'] = results['gt_bboxes_labels'][valid_index]
                
            if 'gt_ignore_flags' in results:
                results['gt_ignore_flags'] = results['gt_ignore_flags'][valid_index]

            if self.bbox_clip_border:
                results['gt_bboxes'].clip_(results['img_shape'])
        
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(max_rotate_degree={self.max_rotate_degree}, '
        repr_str += f'max_translate_ratio={self.max_translate_ratio}, '
        repr_str += f'scaling_ratio_range={self.scaling_ratio_range}, '
        repr_str += f'max_shear_degree={self.max_shear_degree}, '
        repr_str += f'border={self.border}, '
        repr_str += f'border_val={self.border_val}, '
        repr_str += f'bbox_clip_border={self.bbox_clip_border})'
        return repr_str

@TRANSFORMS.register_module()
class RandomIntensity3D(BaseTransform):
    """Randomly adjust the intensity of 3D images.
    
    Args:
        prob (float): The probability to apply the transform. Default: 0.5.
        gamma_range (tuple[float, float]): Range of gamma values for intensity adjustment.
            Default: (0.8, 1.2).
        brightness_range (tuple[float, float]): Range of brightness adjustment.
            Default: (0.8, 1.2).
        contrast_range (tuple[float, float]): Range of contrast adjustment.
            Default: (0.8, 1.2).
    """

    def __init__(self,
                 prob: float = 0.5,
                 gamma_range: Tuple[float, float] = (0.8, 1.2),
                 brightness_range: Tuple[float, float] = (0.8, 1.2),
                 contrast_range: Tuple[float, float] = (0.8, 1.2)) -> None:
        super().__init__()
        self.prob = prob
        self.gamma_range = gamma_range
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range

    def transform(self, results: dict) -> dict:
        """Apply random intensity transforms to 3D images."""
        if random.random() >= self.prob:
            return results
        
        for key in results.get('img_fields', ['img']):
            if key not in results:
                continue
                
            img = results[key]
            
            # Apply gamma correction
            if self.gamma_range is not None:
                gamma = random.uniform(self.gamma_range[0], self.gamma_range[1])
                img_min, img_max = img.min(), img.max()
                img_range = img_max - img_min
                if img_range > 0:
                    # Normalize to [0, 1], apply gamma, then scale back
                    img = ((img - img_min) / img_range) ** gamma * img_range + img_min
            
            # Apply brightness adjustment
            if self.brightness_range is not None:
                brightness = random.uniform(self.brightness_range[0], self.brightness_range[1])
                img = img * brightness
            
            # Apply contrast adjustment
            if self.contrast_range is not None:
                contrast = random.uniform(self.contrast_range[0], self.contrast_range[1])
                mean = img.mean()
                img = (img - mean) * contrast + mean
            
            results[key] = img
            
        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(prob={self.prob}, '
        repr_str += f'gamma_range={self.gamma_range}, '
        repr_str += f'brightness_range={self.brightness_range}, '
        repr_str += f'contrast_range={self.contrast_range})'
        return repr_str

@TRANSFORMS.register_module()
class CropBackground3D(BaseTransform):
    """Crop background from 3D volumetric images and adjust bounding boxes.

    This transform detects background regions in 3D images and crops them out,
    adjusting the bounding box coordinates accordingly. It can work with
    different background detection methods including threshold-based and
    connected component analysis.

    Required Keys:
        - img
        - gt_bboxes (optional)

    Modified Keys:
        - img
        - gt_bboxes
        - img_shape

    Added Keys:
        - crop_offset: The offset used for cropping (d_offset, h_offset, w_offset)

    Args:
        bg_threshold (float): Intensity threshold below which pixels are
            considered background. Can be absolute value or percentile (0-1).
            Defaults to 0.01.
        bg_threshold_type (str): Type of threshold - 'absolute' or 'percentile'.
            Defaults to 'percentile'.
        min_foreground_size (Tuple[int, int, int]): Minimum size of foreground
            regions to keep (depth, height, width). Defaults to (10, 10, 10).
        use_connected_components (bool): Whether to use connected component
            analysis to identify foreground regions. Defaults to True.
        connectivity (int): Connectivity for connected component analysis.
            Can be 6 (face), 18 (edge), or 26 (vertex). Defaults to 26.
        padding (Tuple[int, int, int]): Padding to add around the cropped
            region (depth, height, width). Defaults to (5, 5, 5).
        clip_object_border (bool): Whether to clip objects that exceed
            image boundaries after cropping. Defaults to True.
        img_key (str): The key in the results dictionary storing the image.
            Defaults to 'img'.
    """

    def __init__(self,
                 bg_threshold: float = 0.01,
                 bg_threshold_type: str = 'percentile',
                 min_foreground_size: Tuple[int, int, int] = (10, 10, 10),
                 use_connected_components: bool = True,
                 connectivity: int = 6,
                 padding: Tuple[int, int, int] = (5, 5, 5),
                 clip_object_border: bool = True,
                 img_key: str = 'img') -> None:
        
        if bg_threshold_type not in ['absolute', 'percentile']:
            raise ValueError(f'bg_threshold_type must be "absolute" or "percentile", '
                           f'but got {bg_threshold_type}')
        if connectivity not in [6, 18, 26]:
            raise ValueError(f'connectivity must be 6, 18, or 26, but got {connectivity}')
        
        self.bg_threshold = float(bg_threshold)
        self.bg_threshold_type = bg_threshold_type
        self.min_foreground_size = min_foreground_size
        self.use_connected_components = use_connected_components
        self.connectivity = connectivity
        self.padding = padding
        self.clip_object_border = clip_object_border
        self.img_key = img_key

    def _detect_foreground_mask(self, img: np.ndarray) -> np.ndarray:
        """Detect foreground regions in the 3D image.
        
        Args:
            img (np.ndarray): Input 3D image.
            
        Returns:
            np.ndarray: Binary mask where True indicates foreground.
        """
        # Determine threshold value
        if self.bg_threshold_type == 'percentile':
            threshold = np.percentile(img, self.bg_threshold * 100)
        else:
            threshold = self.bg_threshold
        
        # Create binary mask
        mask = img > threshold
        print('mask shape', mask.shape)
        mask = mask.squeeze()
        print('mask shape', mask.shape)
        
        if self.use_connected_components:
            # Use connected component analysis to identify foreground regions
            from scipy import ndimage
            # Label connected components
            labeled, num_features = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, self.connectivity // 9))

            # Filter components by size
            component_sizes = ndimage.sum(mask, labeled, range(1, num_features + 1))
            min_size = self.min_foreground_size[0] * self.min_foreground_size[1] * self.min_foreground_size[2]

            # Create filtered mask
            filtered_mask = np.zeros_like(mask)

            print('component_sizes', component_sizes)
            print('min_size', min_size)

            print('filtered_mask shape', filtered_mask.shape)
            for i, size in enumerate(component_sizes):
                if size >= min_size:
                    filtered_mask[labeled == i + 1] = True
            print('filtered_mask shape', filtered_mask.shape)

            return filtered_mask
        
        return mask

    def _find_crop_bounds(self, mask: np.ndarray) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
        """Find the bounding box of foreground regions.
        
        Args:
            mask (np.ndarray): Binary foreground mask.
            
        Returns:
            Tuple: ((d_min, d_max), (h_min, h_max), (w_min, w_max))
        """
        # Find non-zero indices along each axis
        d_indices, h_indices, w_indices = np.where(mask)
        
        if len(d_indices) == 0:
            # No foreground found, return full image bounds
            return ((0, mask.shape[0]), (0, mask.shape[1]), (0, mask.shape[2]))
        
        # Get bounds
        d_min, d_max = d_indices.min(), d_indices.max()
        h_min, h_max = h_indices.min(), h_indices.max()
        w_min, w_max = w_indices.min(), w_indices.max()
        
        # Add padding
        d_min = max(0, d_min - self.padding[0])
        d_max = min(mask.shape[0], d_max + self.padding[0])
        h_min = max(0, h_min - self.padding[1])
        h_max = min(mask.shape[1], h_max + self.padding[1])
        w_min = max(0, w_min - self.padding[2])
        w_max = min(mask.shape[2], w_max + self.padding[2])
        
        return ((d_min, d_max), (h_min, h_max), (w_min, w_max))

    def _crop_img(self, results: dict, crop_bounds: Tuple) -> None:
        """Crop the 3D image according to the crop bounds.
        
        Args:
            results (dict): Results dictionary containing the image.
            crop_bounds (Tuple): Crop bounds ((d_min, d_max), (h_min, h_max), (w_min, w_max)).
        """
        img = results[self.img_key]
        (d_min, d_max), (h_min, h_max), (w_min, w_max) = crop_bounds
        
        # Crop the image
        if len(img.shape) == 3:  # D, H, W
            results[self.img_key] = img[d_min:d_max, h_min:h_max, w_min:w_max]
        elif len(img.shape) == 4:  # D, H, W, C
            results[self.img_key] = img[d_min:d_max, h_min:h_max, w_min:w_max, :]
        
        # Update image shape
        results['img_shape'] = results[self.img_key].shape[:3]
        
        # Store crop offset for bbox adjustment
        results['crop_offset'] = (d_min, h_min, w_min)

    def _crop_bboxes(self, results: dict) -> None:
        """Adjust bounding box coordinates after cropping.
        
        Args:
            results (dict): Results dictionary containing bounding boxes.
        """
        if 'gt_bboxes' not in results or len(results['gt_bboxes']) == 0:
            return
        
        if 'crop_offset' not in results:
            return
        
        bboxes = results['gt_bboxes']
        d_offset, h_offset, w_offset = results['crop_offset']
        
        # Adjust bbox coordinates by subtracting the crop offset
        bboxes.translate_((-w_offset, -h_offset, -d_offset))
        
        # Clip bboxes to new image boundaries
        if self.clip_object_border:
            bboxes.clip_(results['img_shape'])
        
        # Remove bboxes that are completely outside the cropped image
        valid_mask = bboxes.is_inside(results['img_shape'])
        if not valid_mask.all():
            results['gt_bboxes'] = bboxes[valid_mask]
            
            # Also update related fields
            if 'gt_bboxes_labels' in results:
                results['gt_bboxes_labels'] = results['gt_bboxes_labels'][valid_mask]
            if 'gt_ignore_flags' in results:
                results['gt_ignore_flags'] = results['gt_ignore_flags'][valid_mask]

    def transform(self, results: dict) -> dict:
        """Apply the crop background transformation.
        
        Args:
            results (dict): Result dict containing the image data.
            
        Returns:
            dict: The result dict with background cropped and bboxes adjusted.
        """
        if self.img_key not in results:
            raise KeyError(f"'{self.img_key}' not found in results dictionary.")
        
        img = results[self.img_key]
        
        if not isinstance(img, np.ndarray):
            raise TypeError(f"Image must be a numpy array, but got {type(img)}")
        
        # Detect foreground mask
        foreground_mask = self._detect_foreground_mask(img)
        # Find crop bounds
        crop_bounds = self._find_crop_bounds(foreground_mask)
        
        # Crop the image
        self._crop_img(results, crop_bounds)
        
        # Adjust bounding boxes
        self._crop_bboxes(results)
        
        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(bg_threshold={self.bg_threshold}, '
        repr_str += f"bg_threshold_type='{self.bg_threshold_type}', "
        repr_str += f'min_foreground_size={self.min_foreground_size}, '
        repr_str += f'use_connected_components={self.use_connected_components}, '
        repr_str += f'connectivity={self.connectivity}, '
        repr_str += f'padding={self.padding}, '
        repr_str += f'clip_object_border={self.clip_object_border}, '
        repr_str += f"img_key='{self.img_key}')"
        return repr_str
