#%%
import json
import matplotlib.pyplot as plt
import numpy as np
import os
import SimpleITK as sitk
from matplotlib.patches import Rectangle

import os,sys
import json
# append paret  
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir)))
# parent paretnt
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir, os.path.pardir)))
from mmengine.registry import init_default_scope

# Initialize the default scope for MMDetection
init_default_scope('mmdet')

# Define dataset and dataloader
from mmdet.datasets import CocoDataset
from mmengine.config import Config

from mmdet.structures import DetDataSample
import matplotlib.pyplot as plt
from mmdet.models.data_preprocessors import (BatchFixedSizePad,
                                             BatchSyncRandomResize,
                                             DetDataPreprocessor,
                                             DetDataPreprocessor3D,
                                             MultiBranchDataPreprocessor)
from mmengine.dataset import DefaultSampler
from mmdet.datasets.samplers import AspectRatioBatchSampler

from mmengine.registry import MODELS, DATASETS, RUNNERS
# import runner
from mmengine.runner import Runner
import numpy as np
from torch.utils.data import DataLoader
from mmdet.models.data_preprocessors import DetDataPreprocessor3D

import torch


# seed = 45
# torch.manual_seed(seed)
# np.random.seed(seed)
# switch the channel to 1dim

dataset_cfg = {
    # 'type': 'AMOS22Dataset',
    # 'type': 'VERSE2020Dataset',
    # 'type': 'LUNA16Dataset',
    'type': 'ArtilleryDataset',
    # 'data_root': '/home/lukas/data/amos22/',
    # 'data_root': '/home/lukas/data/VerSe2020/',
    # 'data_root': '/home/lukas/data/LUNA16/',/
    'data_root': '/home/lukas/data/ARTILLERY/',
    # 'ann_file': 'annotations/amos22_train_binary_128x128x128.json',
    # 'ann_file': 'annotations/verse2020_train_binary_128x128x128.json',
    # 'ann_file': 'annotations/luna16_val.json',
    'ann_file': 'annotations/artillery_val_6months_balanced.json',
    'data_prefix': {'img': ''},
    'filter_cfg': {'filter_empty_gt': True, 'min_size': 10},

    'pipeline': [
        {'type': 'LoadImageFromFile3D', 'imdecode_backend': 'Numpy'},
        # {'type': 'LoadAnnotations3D', 'with_bbox': True},

        # {'type': 'MonaiTransforms', 'monai_transforms': [
        #     {'type': 'Resized', 'args': {"keys": "img", "spatial_size": (256, 256, 256)}}
        # ]},

        # # # {'type': 'Spacing3D', 'target_spacing': (2, 2, 2)},


        {'type': 'RandomAffine3D', 

        'max_rotate_degree': (10, 10, 10),
         'max_translate_ratio': (0.1, 0.1, 0.1),
         'scaling_ratio_range': (0.9, 1.1),
         'max_shear_degree': (5, 5, 5),
        #  'border': (0, 0, 0),
        #  'border_val': 0,
        #  'bbox_clip_border': True
        },

        # {'type': 'RandomIntensity3D', 'prob': 1.0,

        #  'gamma_range': (0.8, 1.2),
        #  'brightness_range': (0.8, 1.2),
        #  'contrast_range': (0.8, 1.2)},

        # {'type': 'RandomFlip3D', 'direction': 'z', 'prob': 1.0},


        # {'type': 'Resize3D', 'scale': (256, 256, 256)},
        # {'type': 'CropBackground3D', 'bg_threshold': 0.9},
        # {'type': 'Resize3D', 'scale': (128, 128, 128)},

        # {'type': 'Normalize3D'},
        {'type': 'PackDetInputs'}
    ]
}


dataset = DATASETS.build(dataset_cfg)
index = np.random.randint(0, len(dataset))
print(index)
sample2 = dataset[index]
sample = dataset[index-1]
# from cdhw to ncdhw
print(sample['inputs'].shape)


preprocessors = DetDataPreprocessor3D(mean=[208.06], std=[27616.22])

# Create a copy of the sample for preprocessing
preprocessed_instance = sample.copy()
preprocessed_instance['inputs'] = [preprocessed_instance['inputs']]
preprocessed_instance['data_samples'] = [preprocessed_instance['data_samples']]

preprocessed_data = preprocessors(preprocessed_instance)

image = preprocessed_data['inputs'][0][0]


print(image.shape)
print("min max mean std", image.min(), image.max(), image.mean(), image.std())
# visualize
def visualize_bboxes(image, bounding_boxes, labels, mode='per_box'):
    if mode == 'per_box':
        for i, bbox in enumerate(bounding_boxes):
            print(bbox)
            bbox = bbox.numpy()[0]

            fig, axs = plt.subplots(1, 3, figsize=(15, 5))
            # 3 subplots for each axis
            axs[0].imshow(image[int(bbox[2] + 0.5*(bbox[5] - bbox[2])), :, :])
            axs[0].scatter(bbox[0], bbox[1], c='r')

            axs[0].add_patch(plt.Rectangle((bbox[0], bbox[1]), bbox[3]-bbox[0], bbox[4]-bbox[1], fill=False, edgecolor='red', linewidth=2))
            axs[0].text(bbox[0], bbox[1], labels[i], fontsize=12, color='red')
            
            axs[1].imshow(image[:, int(bbox[1] + 0.5*(bbox[4] - bbox[1])), :])
            axs[1].scatter(bbox[0], bbox[2], c='r')
            axs[1].add_patch(plt.Rectangle((bbox[0], bbox[2]), bbox[3]-bbox[0], bbox[5]-bbox[2], fill=False, edgecolor='red', linewidth=2))
            axs[1].text(bbox[0], bbox[2], labels[i], fontsize=12, color='red')
            
            axs[2].imshow(image[:, :, int(bbox[0] + 0.5*(bbox[3] - bbox[0]))])
            axs[2].scatter(bbox[1], bbox[2], c='r')
            axs[2].add_patch(plt.Rectangle((bbox[1], bbox[2]), bbox[4]-bbox[1], bbox[5]-bbox[2], fill=False, edgecolor='red', linewidth=2))
            axs[2].text(bbox[1], bbox[2], labels[i], fontsize=12, color='red')

            plt.show()
    elif mode == 'all_boxes':
        fig, axs = plt.subplots(1, 3, figsize=(15, 5))
        # Compute middle slices
        mid_z = image.shape[0] // 2

        mid_y = image.shape[1] // 2
        mid_x = image.shape[2] // 2
        # Axial (z), Coronal (y), Sagittal (x)
        axs[0].imshow(image[mid_z, :, :])
        axs[1].imshow(image[:, mid_y, :])
        axs[2].imshow(image[:, :, mid_x])
        for i, bbox in enumerate(bounding_boxes):
            bbox = bbox.numpy()[0]
            # Axial view (z = mid_z)
            axs[0].add_patch(plt.Rectangle((bbox[0], bbox[1]), bbox[3]-bbox[0], bbox[4]-bbox[1], fill=False, edgecolor='red', linewidth=2))
            axs[0].text(bbox[0], bbox[1], labels[i], fontsize=12, color='red')
            # Coronal view (y = mid_y)
            axs[1].add_patch(plt.Rectangle((bbox[0], bbox[2]), bbox[3]-bbox[0], bbox[5]-bbox[2], fill=False, edgecolor='red', linewidth=2))
            axs[1].text(bbox[0], bbox[2], labels[i], fontsize=12, color='red')
            # Sagittal view (x = mid_x)
            axs[2].add_patch(plt.Rectangle((bbox[1], bbox[2]), bbox[4]-bbox[1], bbox[5]-bbox[2], fill=False, edgecolor='red', linewidth=2))
            axs[2].text(bbox[1], bbox[2], labels[i], fontsize=12, color='red')
        plt.show()
    else:
        raise ValueError(f"Unknown mode: {mode}")

# visualize_bboxes(image, bounding_boxes, labels, mode='all_boxes')

def visualize_image(image):
    center = image.shape[0] // 2
    plt.figure()
    plt.imshow(image[center, :, :])
    plt.show()
    plt.figure()
    plt.imshow(image[:, center, :])
    plt.show()
    plt.figure()
    plt.imshow(image[:, :, center])
    plt.show()

visualize_image(image)


# #%%
# preprocessors = DetDataPreprocessor3D()
# # put instance['inputs'] into a list and data_samples into a list
# preprocessed_instance_input = sample.copy()
# preprocessed_instance_input['inputs'] = [sample['inputs'], sample['inputs']]
# preprocessed_instance_input['data_samples'] = [sample['data_samples'], sample['data_samples']]

# preprocessed_data = preprocessors(preprocessed_instance_input)

# batch = 1
# image = preprocessed_data['inputs'][batch][0]
# print(image.shape)

# print(image.min(), image.max(), image.mean(), image.std())
# data_instance = preprocessed_data['data_samples'][batch]
# bounding_boxes = data_instance.gt_instances.bboxes
# labels = data_instance.gt_instances.labels
# print(labels)

# print(bounding_boxes) 
# # split boundign box to xyz and xyz
# print("min, max, mean, std", image.min(), image.max(), image.mean(), image.std())

# # visualize
# for i, bbox in enumerate(bounding_boxes):
#     print(bbox)
#     bbox = bbox.numpy()
#     fig, axs = plt.subplots(1, 3, figsize=(15, 5))
#     # 3 subplots for each axis
#     axs[0].imshow(image[int(bbox[2] + 0.5*(bbox[5] - bbox[2])), :, :])
#     axs[0].scatter(bbox[0], bbox[1], c='r')
#     axs[0].add_patch(Rectangle((bbox[0], bbox[1]), bbox[3]-bbox[0], bbox[4]-bbox[1], fill=False, edgecolor='red', linewidth=2))
#     axs[0].text(bbox[0], bbox[1], labels[i], fontsize=12, color='red')
    
#     axs[1].imshow(image[:, int(bbox[1] + 0.5*(bbox[4] - bbox[1])), :])
#     axs[1].scatter(bbox[0], bbox[2], c='r')
#     axs[1].add_patch(Rectangle((bbox[0], bbox[2]), bbox[3]-bbox[0], bbox[5]-bbox[2], fill=False, edgecolor='red', linewidth=2))
#     axs[1].text(bbox[0], bbox[2], labels[i], fontsize=12, color='red')
    
#     axs[2].imshow(image[:, :, int(bbox[0] + 0.5*(bbox[3] - bbox[0]))])
#     axs[2].scatter(bbox[1], bbox[2], c='r')
#     axs[2].add_patch(Rectangle((bbox[1], bbox[2]), bbox[4]-bbox[1], bbox[5]-bbox[2], fill=False, edgecolor='red', linewidth=2))
#     axs[2].text(bbox[1], bbox[2], labels[i], fontsize=12, color='red')

#     plt.show()
#%%
dataset_cfg = {
    'type': 'CocoDataset',
    'data_root': '/home/lukas/data/coco/',
    'ann_file': 'annotations/instances_train2017.json',
    'data_prefix': {'img': 'train2017/'},
    'filter_cfg': {'filter_empty_gt': True, 'min_size': 32},
    'pipeline': [
        {'type': 'LoadImageFromFile', 'backend_args': None},
        {'type': 'LoadAnnotations', 'with_bbox': True},
        {'type': 'Resize', 'scale': (1300, 800), 'keep_ratio': True},
        {'type': 'RandomFlip', 'prob': 1.0},
        {'type': 'RandomAffine', 'max_rotate_degree': 10 ,
         'max_translate_ratio': 0,
         'scaling_ratio_range': (1, 1),},

        {'type': 'PackDetInputs'}
    ]
}
dataset_coco = DATASETS.build(dataset_cfg)
instance = dataset_coco[1]
instance2 = dataset_coco[2]
image = instance['inputs']
image = image.numpy()
# out first dimenison into last place
print(image.shape)
print(image.min(), image.max(), image.mean(), image.std())
image = image.transpose(1, 2, 0)

data_instance = instance['data_samples']
bboxes = data_instance.gt_instances.bboxes
print("min, max, mean, std", image.min(), image.max(), image.mean(), image.std())
# image is bgr not rgb
image = image[..., ::-1]
plt.figure()
plt.imshow(image)
for box in bboxes:
    bbox = box.numpy()[0]
    print(bbox)
    plt.scatter(bbox[0], bbox[1], c='r')
    plt.gca().add_patch(Rectangle((bbox[0], bbox[1]), bbox[2] - bbox[0], bbox[3] - bbox[1], fill=False, edgecolor='red', linewidth=2))
    # get category name
plt.show()

#%%

# preprocessors = DetDataPreprocessor(mean=[123.675, 116.28, 103.53],
#         std=[58.395, 57.12, 57.375],
#         bgr_to_rgb=True,)
# # put instance['inputs'] into a list and data_samples into a list
# preprocessed_instance_input = instance.copy()
# preprocessed_instance_input['inputs'] = [instance['inputs'], instance2['inputs']]
# preprocessed_instance_input['data_samples'] = [instance['data_samples'], instance2['data_samples']]

# batch = 0
# preprocessed_data = preprocessors(preprocessed_instance_input)
# image = preprocessed_data['inputs']
# image = image.numpy()[batch]
# # out first dimenison into last place
# print(image.shape)
# print(image.min(), image.max(), image.mean(), image.std())

# image = image.transpose(1, 2, 0)
# # imgae to brg 


# data_instance = preprocessed_data['data_samples'][batch]
# bboxes = data_instance.gt_instances.bboxes
# print("min, max, mean, std", image.min(), image.max(), image.mean(), image.std())

# plt.figure()
# plt.imshow(image)
# for box in bboxes:
#     bbox = box.numpy()
#     print(bbox)
#     plt.scatter(bbox[0], bbox[1], c='r')
#     plt.gca().add_patch(Rectangle((bbox[0], bbox[1]), bbox[2] - bbox[0], bbox[3] - bbox[1], fill=False, edgecolor='red', linewidth=2))
#     # get category name

# plt.show()



# #%% array display test
# import numpy as np
# import matplotlib.pyplot as plt

# # make 2D grid chekered grid of size 50, 100 H, W ->y, x
# grid = np.indices((50, 100))
# # make checkerboard pattern
# checkerboard = (grid[0] // 10 + grid[1] // 10) % 2
# print(checkerboard.shape)
# # make a circle
# plt.imshow(checkerboard, cmap='gray')
# point = (50, 25) # X, Y -> W, H
# plt.scatter(*point, c='r')
# # this displays correctly zakaj je zamenjan who the fuck knows

# # now for 3D D, H, W
# grid_3D = np.indices((50, 100, 200))
# print(grid_3D.shape)
# checkerboard_3D = (grid_3D[0] // 10 + grid_3D[1] // 10 + grid_3D[2] // 10) % 2
# print(checkerboard_3D.shape)

# point_3D = (100, 50, 25) # WHD x y z

# fig, axs = plt.subplots(1, 3, figsize=(15, 5))  
# axs[0].imshow(checkerboard_3D[point_3D[2], :, :])
# axs[0].scatter(point_3D[0], point_3D[1], c='r')
# axs[0].set_title('X axis')
# # add rectangel
# axs[0].add_patch(Rectangle((45, 95), 50, 5, 
#                                     fill=False, edgecolor='red', linewidth=2))

# axs[1].imshow(checkerboard_3D[:, point_3D[1], :])
# axs[1].scatter(point_3D[0], point_3D[2], c='r')
# axs[1].set_title('Y axis')
# axs[2].imshow(checkerboard_3D[:, :, point_3D[0]])
# axs[2].scatter(point_3D[1], point_3D[2], c='r')
# axs[2].set_title('Z axis')

# #%%
