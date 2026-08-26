# dataset settings
dataset_type = 'VERSE2020Dataset'
data_root = '/home/lukas/data/VerSe2020/'

# Example to use different file client
# Method 1: simply set the data root and let the file I/O module
# automatically infer from prefix (not support LMDB and Memcache yet)

# data_root = 's3://openmmlab/datasets/detection/coco/'

# Method 2: Use `backend_args`, `file_client_args` in versions before 3.0.0rc6
# backend_args = dict(
#     backend='petrel',
#     path_mapping=dict({
#         './data/': 's3://openmmlab/datasets/detection/',
#         'data/': 's3://openmmlab/datasets/detection/'
#     }))
backend_args = None

train_pipeline = [
    dict(type='LoadImageFromFile3D', backend_args=backend_args, imdecode_backend='Numpy'),
    dict(type='LoadAnnotations3D', with_bbox=True),
    dict(type='RandomIntensity3D', prob=1.0,
         gamma_range=(0.8, 1.2),
         brightness_range=(0.8, 1.2),
         contrast_range=(0.8, 1.2)),

    {'type': 'RandomAffine3D', 
     'max_rotate_degree': (5, 5, 5),
     'max_translate_ratio': (0.1, 0.1, 0.1),
     'scaling_ratio_range': (0.9, 1.1),
    #  'max_shear_degree': (0, 0, 0),
     'border': (0, 0, 0),
     'border_val': 0,
     'bbox_clip_border': True
     },

    # dict(type='RandomFlip3D', prob=0.5),
    # dict(type='Normalize3D'),
    dict(type='PackDetInputs')
]

test_pipeline = [
    dict(type='LoadImageFromFile3D', backend_args=backend_args, imdecode_backend='Numpy'),
    dict(type='LoadAnnotations3D', with_bbox=True),
    # dict(type='Resize3D', scale=(256, 256, 256)),
    dict(type='Normalize3D'),

    # dict(type='Spacing3D', target_spacing=(2, 2, 2)),

    # If you don't have a gt annotation, delete the pipeline
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]
train_dataloader = dict(
    batch_size=4,
    num_workers=2,
    persistent_workers=True,
    pin_memory=True,
    prefetch_factor=4,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/verse2020_train_binary_128x128x128.json',
        data_prefix=dict(img=''),
        filter_cfg=dict(filter_empty_gt=True, min_size=5),
        pipeline=train_pipeline,
        backend_args=backend_args))

# overfit testing

val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/verse2020_val_binary_128x128x128.json',
        data_prefix=dict(img=''),
        test_mode=True,
        pipeline=test_pipeline,
        backend_args=backend_args))
test_dataloader = val_dataloader

val_evaluator = dict(
    type='MedicalMetric',
    ann_file=data_root + 'annotations/verse2020_val_binary_128x128x128.json',
    metric='bbox',
    format_only=False,
    backend_args=backend_args)
test_evaluator = val_evaluator

# inference on test dataset and
# format the output results for submission.
# test_dataloader = dict(
#     batch_size=1,
#     num_workers=2,
#     persistent_workers=True,
#     drop_last=False,
#     sampler=dict(type='DefaultSampler', shuffle=False),
#     dataset=dict(
#         type=dataset_type,
#         data_root=data_root,
#         ann_file=data_root + 'annotations/image_info_test-dev2017.json',
#         data_prefix=dict(img='test2017/'),
#         test_mode=True,
#         pipeline=test_pipeline))
# test_evaluator = dict(
#     type='CocoMetric',
#     metric='bbox',
#     format_only=True,
#     ann_file=data_root + 'annotations/image_info_test-dev2017.json',
#     outfile_prefix='./work_dirs/coco_detection/test')
