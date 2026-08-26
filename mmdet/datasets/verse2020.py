import copy
import os.path as osp
from typing import List, Union

import numpy as np
from mmengine.fileio import get_local_path

from mmdet.registry import DATASETS
from .api_wrappers import COCO
from .base_det_dataset import BaseDetDataset

@DATASETS.register_module()
class VERSE2020Dataset(BaseDetDataset):
    """Dataset for AMOS22 3D medical images using COCO-style annotations."""

    METAINFO = {
            'classes': (
                'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7',  # Cervical
                'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9', 'T10', 'T11', 'T12', 'T13',  # Thoracic
                'L1', 'L2', 'L3', 'L4', 'L5', 'L6'  # Lumbar
            ),
        'palette': [
            (220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230),
            (106, 0, 228), (0, 60, 100), (0, 80, 100), (0, 0, 70), 
            (0, 0, 192)
        ]
    }
    # Use COCO API for loading annotations
    COCOAPI = COCO
    ANN_ID_UNIQUE = True

    def load_data_list(self) -> List[dict]:
        """Load annotations from a COCO-style annotation file.

        Returns:
            List[dict]: A list of annotation data for 3D medical images.
        """
        with get_local_path(
                self.ann_file, backend_args=self.backend_args) as local_path:
            self.coco = self.COCOAPI(local_path)
        
        # Get categories and create mapping
        self.cat_ids = self.coco.get_cat_ids(
            cat_names=self.metainfo['classes'])
        self.cat2label = {cat_id: i for i, cat_id in enumerate(self.cat_ids)}
        self.cat_img_map = copy.deepcopy(self.coco.cat_img_map)

        # Get all image ids
        img_ids = self.coco.get_img_ids()
        data_list = []
        total_ann_ids = []
        
        for img_id in img_ids:
            raw_img_info = self.coco.load_imgs([img_id])[0]
            raw_img_info['img_id'] = img_id

            # Get annotations for this image
            ann_ids = self.coco.get_ann_ids(img_ids=[img_id])
            raw_ann_info = self.coco.load_anns(ann_ids)
            total_ann_ids.extend(ann_ids)

            parsed_data_info = self.parse_data_info({
                'raw_ann_info': raw_ann_info,
                'raw_img_info': raw_img_info
            })
            data_list.append(parsed_data_info)

        if self.ANN_ID_UNIQUE:
            print(f"Checking if annotation ids in '{self.ann_file}' are unique...")
            print(f"Total number of annotations: {len(total_ann_ids)}")
            print(f"Number of unique annotations: {len(set(total_ann_ids))}")
            assert len(set(total_ann_ids)) == len(
                total_ann_ids
            ), f"Annotation ids in '{self.ann_file}' are not unique!"

        del self.coco
        return data_list

    def parse_data_info(self, raw_data_info: dict) -> Union[dict, List[dict]]:
        """Parse raw annotation to target format.

        Args:
            raw_data_info (dict): Raw data information load from annotation file

        Returns:
            Union[dict, List[dict]]: Parsed annotation.
        """
        img_info = raw_data_info['raw_img_info']
        ann_info = raw_data_info['raw_ann_info']

        data_info = {}

        # Handle 3D image path
        img_path = osp.join(self.data_prefix['img'], img_info['file_name'])
        data_info['img_path'] = img_path
        data_info['img_id'] = img_info['img_id']

        # binary path
        binary_path = osp.join(self.data_prefix['img'], img_info['binary_path'])
        data_info['binary_img_path'] = binary_path
        
        # 3D volume dimensions - these should be included in your COCO-style annotations
        # image is read into D H W
        data_info['depth'] = img_info['image_size'][0]
        data_info['height'] = img_info['image_size'][1]
        data_info['width'] = img_info['image_size'][2]


        
        # Optional medical image specific metadata
        data_info['spacing'] = img_info.get('image_spacing', [1.0, 1.0, 1.0])  # voxel spacing
        data_info['origin'] = img_info.get('origin', [0.0, 0.0, 0.0])    # image origin
        data_info['direction'] = img_info.get('image_direction', None)          # image direction

        instances = []
        for i, ann in enumerate(ann_info):
            instance = {}

            if ann.get('ignore', False):
                continue

            # Get bounding box coordinates
            # Assuming bbox format is [x1, y1, z1, width, height, depth]
            x1, y1, z1, w, h, d = ann['bbox']
            
            # Convert to [x1, y1, z1, x2, y2, z2] format
            bbox = [x1, y1, z1, x1 + w, y1 + h, z1 + d]

            # # Validate bbox
            # if not self._is_valid_bbox_3d(bbox, img_info):
            #     continue

            # # Check if bbox is within volume bounds
            # if not self._is_within_bounds(bbox, img_info):
            #     continue

            # # Check area/volume
            # if ann.get('area', 0) <= 0 or w < 1 or h < 1 or d < 1:
            #     continue

            # if ann['category_id'] not in self.cat_ids:
            #     continue

            instance['bbox'] = bbox
            instance['bbox_label'] = self.cat2label[ann['category_id']]
            
            # Handle ignore flag
            instance['ignore_flag'] = 1 if ann.get('iscrowd', False) else 0

            # Handle segmentation if available
            if ann.get('segmentation', None):
                instance['mask'] = ann['segmentation']

            instances.append(instance)
            
        data_info['instances'] = instances
        return data_info

    def _is_valid_bbox_3d(self, bbox, img_info) -> bool:
        """Check if 3D bounding box is valid."""
        x1, y1, z1, x2, y2, z2 = bbox
        
        # Basic size check
        if x1 >= x2 or y1 >= y2 or z1 >= z2:
            return False
            
        # Minimum size check (can be adjusted)
        min_size = 4  # minimum size in voxels
        if ((x2 - x1) < min_size or (y2 - y1) < min_size or 
            (z2 - z1) < min_size):
            return False
            
        return True

    def _is_within_bounds(self, bbox, img_info) -> bool:
        """Check if bbox is within volume bounds."""
        x1, y1, z1, x2, y2, z2 = bbox
        
        if (x2 > img_info['width'] or y2 > img_info['height'] or 
            (img_info.get('depth') and z2 > img_info['depth'])):
            return False
            
        if x1 < 0 or y1 < 0 or z1 < 0:
            return False
            
        return True

    def filter_data(self) -> List[dict]:
        """Filter annotations according to filter_cfg."""
        if self.test_mode:
            return self.data_list

        if self.filter_cfg is None:
            return self.data_list

        filter_empty_gt = self.filter_cfg.get('filter_empty_gt', False)
        min_size = self.filter_cfg.get('min_size', 0)

        ids_with_ann = set(data_info['img_id'] for data_info in self.data_list)
        ids_in_cat = set()
        for i, class_id in enumerate(self.cat_ids):
            ids_in_cat |= set(self.cat_img_map[class_id])
        ids_in_cat &= ids_with_ann

        valid_data_infos = []
        for i, data_info in enumerate(self.data_list):
            img_id = data_info['img_id']
            width = data_info['width']
            height = data_info['height']
            depth = data_info.get('depth', float('inf'))
            
            if filter_empty_gt and img_id not in ids_in_cat:
                continue
                
            # Modified to consider 3D volume size
            if min(width, height, depth) >= min_size:
                valid_data_infos.append(data_info)

        return valid_data_infos