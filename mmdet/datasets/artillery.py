import copy
import os.path as osp
from typing import Any, Dict, List, Optional

import numpy as np
from mmengine.dataset import BaseDataset
from mmengine.fileio import get_local_path, load

from mmdet.registry import DATASETS


@DATASETS.register_module()
class ArtilleryDataset(BaseDataset):
    """Dataset for ARTILLERY BMD regression from 3D CT volumes.

    This dataset reads samples from a JSON file produced by
    ``create_artillery_json.py``. Each sample corresponds to one CT exam with
    a continuous bone mineral density (BMD) target instead of detection style
    annotations.

    Expected JSON structure::

        {
            "info": {...},
            "images": [
                {
                    "id": int,
                    "art_id": str,
                    "file_name": "ART0001.nii.gz",
                    "binary_path": "binary_images_128x128x128/ART0001.npy",
                    "image_size": [D, H, W],
                    "image_spacing": [sx, sy, sz],
                    "image_origin": [...],
                    "image_direction": [...],
                    "bmd1": 0.832,
                    "bmd2": 0.832,
                    "age": 65.0,
                    "t_score1": -2.1,
                    "t_score2": -2.1,
                    "z_score1": -1.5,
                    "z_score2": -1.5,
                    "time_gap": 5.5,
                    "ct_date": "2024-01-01",
                    "bmd1_date": "2024-05-30",
                    "bmd2_date": "2024-05-30",
                    ...
                },
                ...
            ]
        }

    Args:
        backend_args (dict, optional): Arguments to instantiate the file
            backend. Defaults to None.
    """

    METAINFO: Dict[str, Any] = dict(task='regression', target='bmd1')

    def __init__(self, *args, backend_args: Optional[dict] = None, **kwargs):
        self.backend_args = copy.deepcopy(backend_args)
        super().__init__(*args, **kwargs)

    def load_data_list(self) -> List[dict]:
        """Load regression samples from the annotation JSON."""
        if not isinstance(self.ann_file, str):
            raise TypeError('`ann_file` should be a string path to the JSON.')

        with get_local_path(self.ann_file, backend_args=self.backend_args) as local_path:
            raw_data = load(local_path)

        if not isinstance(raw_data, dict):
            raise TypeError('Annotation file must contain a dict with an `images` field.')

        images = raw_data.get('images', [])
        data_list: List[dict] = []

        for img_info in images:
            data_info = self.parse_data_info(img_info)
            if data_info is not None:
                data_list.append(data_info)

        return data_list

    def parse_data_info(self, img_info: Dict[str, Any]) -> Optional[dict]:
        """Convert a raw image record into the dataset format."""
        if img_info.get('bmd1') is None:
            # Skip samples without regression target if required downstream.
            return None

        img_prefix: Optional[str] = None
        binary_prefix: Optional[str] = None
        if isinstance(self.data_prefix, dict):
            img_prefix = self.data_prefix.get('img')
            binary_prefix = self.data_prefix.get('binary')
        elif isinstance(self.data_prefix, str):
            img_prefix = self.data_prefix

        bmd_scalar = self._as_float(img_info.get('bmd1'))
        if bmd_scalar is None:
            return None

        data_info: Dict[str, Any] = dict(
            img_id=img_info.get('id'),
            art_id=img_info.get('art_id'),
            image_size=img_info.get('image_size'),
            image_spacing=img_info.get('image_spacing'),
            image_origin=img_info.get('image_origin'),
            image_direction=img_info.get('image_direction'),
            age=self._as_float(img_info.get('age')),
            t_score=self._as_float(img_info.get('t_score1')),
            t_score2=self._as_float(img_info.get('t_score2')),
            z_score=self._as_float(img_info.get('z_score1')),
            z_score2=self._as_float(img_info.get('z_score2')),
            time_gap=self._as_float(img_info.get('time_gap')),
            ct_date=img_info.get('ct_date'),
            bmd_date=img_info.get('bmd1_date'),
            bmd2_date=img_info.get('bmd2_date'),

        )

        data_info['bmd'] = bmd_scalar
        data_info['regression_target'] = bmd_scalar
        data_info['gt_regression_target'] = np.array([bmd_scalar], dtype=np.float32)


        class_name = img_info.get('class')
        if class_name is not None:
            if class_name == 'osteoporosis':
                class_id = 0
            elif class_name == 'osteopenia':
                class_id = 1
            else:
                # normal
                class_id = 2
            data_info['class_id'] = class_id
            data_info['gt_class_label'] = class_id
            data_info['gt_label'] = class_id

        file_name = img_info.get('file_name')
        if file_name is not None:
            if img_prefix:
                data_info['img_path'] = osp.join(img_prefix, file_name)
            else:
                data_info['img_path'] = file_name

        binary_path = img_info.get('binary_path')
        if binary_path is not None:
            if binary_prefix:
                data_info['binary_img_path'] = osp.join(binary_prefix, binary_path)
            elif img_prefix:
                # Fallback: join using the same prefix as raw images.
                data_info['binary_img_path'] = osp.join(img_prefix, binary_path)
            else:
                data_info['binary_img_path'] = binary_path


        data_info['depth'] = img_info.get('image_size')[0]  
        data_info['height'] = img_info.get('image_size')[1]
        data_info['width'] = img_info.get('image_size')[2]

        data_info['spacing'] = img_info.get('image_spacing', [1.0, 1.0, 1.0])  # voxel spacing
        data_info['origin'] = img_info.get('image_origin', [0.0, 0.0, 0.0])    # image origin
        data_info['direction'] = img_info.get('image_direction', None)          # image direction

        return data_info

    def filter_data(self) -> List[dict]:
        """Optional filtering hooks for regression-specific constraints."""
        if self.test_mode or self.filter_cfg is None:
            return self.data_list

        min_time_gap = self.filter_cfg.get('min_time_gap')
        max_time_gap = self.filter_cfg.get('max_time_gap')
        require_bmd = self.filter_cfg.get('require_bmd', True)

        filtered: List[dict] = []
        for data_info in self.data_list:
            bmd_val = data_info.get('bmd')
            time_gap = data_info.get('time_gap')

            if require_bmd and (bmd_val is None or np.isnan(bmd_val)):
                continue
            if min_time_gap is not None and time_gap is not None and time_gap < min_time_gap:
                continue
            if max_time_gap is not None and time_gap is not None and time_gap > max_time_gap:
                continue

            filtered.append(data_info)

        return filtered

    @staticmethod
    def _as_float(value: Any) -> Optional[float]:
        """Helper to convert values to float if possible."""
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _t_score_to_class_id(t_score: Optional[float]) -> Optional[int]:
        """Convert T-score to class ID based on WHO criteria.
        
        Args:
            t_score: T-score value (can be None)
            
        Returns:
            class_id: 1 for Normal, 2 for Osteopenic, 3 for Osteoporotic, or None
            Note: This returns 1-indexed class_id. For model training, this is
            converted to 0-indexed (0, 1, 2) in parse_data_info.
        """
        if t_score is None or np.isnan(t_score):
            return None
        
        # WHO criteria for bone density classification:
        # Normal: T-score >= -1.0
        # Osteopenic: -2.5 <= T-score < -1.0
        # Osteoporotic: T-score < -2.5
        if t_score >= -1.0:
            return 1  # Normal
        elif t_score >= -2.5:
            return 2  # Osteopenic
        else:
            return 3  # Osteoporotic
