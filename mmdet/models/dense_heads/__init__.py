# Copyright (c) OpenMMLab. All rights reserved.
from .deformable_detr_head import DeformableDETRHead
from .deformable_detr3d_head import DeformableDETR3DHead
from .detr_head import DETRHead
from .detr3d_head import DETR3DHead, DETR3DSingleObjectHead
from .detr3d_regression_head import DETR3DRegressionHead
from .detr3d_classification_head import DETR3DClassificationHead
from .deformable_detr3d_regression_head import DeformableDETR3DRegressionHead
from .deformable_detr3d_classification_head import \
    DeformableDETR3DClassificationHead
from .deformable_detr3d_multitask_head import DeformableDETR3DMultiTaskHead
from .dino_head import DINOHead
from .dino3d_head import DINO3DHead

__all__ = [
    'DETRHead',
    'DETR3DHead',
    'DeformableDETRHead',
    'DINOHead',
    'DeformableDETR3DHead',
    'DETR3DSingleObjectHead',
    'DINO3DHead',
    'DETR3DRegressionHead',
    'DETR3DClassificationHead',
    'DeformableDETR3DRegressionHead',
    'DeformableDETR3DClassificationHead',
    'DeformableDETR3DMultiTaskHead'
]
