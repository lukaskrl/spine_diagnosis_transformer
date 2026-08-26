# dataset settings
dataset_type = 'ArtilleryDataset'
data_root = '/home/lukas/data/ARTILLERY/'

backend_args = None

train_pipeline = [
    dict(type='LoadImageFromFile3D', backend_args=backend_args, imdecode_backend='Numpy'),
    # For regression, we don't need LoadAnnotations3D with bboxes
    # The gt_regression_target is already in data_info from the dataset
    # dict(type='LoadAnnotations3D', with_bbox=True),  # Not needed for regression


    # {'type': 'RandomAffine3D', 
    # #  'max_rotate_degree': (5, 5, 5),
    # #  'max_translate_ratio': (0.1, 0.1, 0.1),
    # #  'scaling_ratio_range': (0.9, 1.1),
    # #  'max_shear_degree': (0, 0, 0),
    # #  'border': (0, 0, 0),
    # #  'border_val': 0,
    # #  'bbox_clip_border': True
    #  },
    # dict(type='RandomFlip3D', prob=0.5),
    # dict(type='Normalize3D'),
    dict(
        type='PackRegressionInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'art_id', 'bmd',
                   'regression_target', 'gt_regression_target'))
]

test_pipeline = [
    dict(type='LoadImageFromFile3D', backend_args=backend_args, imdecode_backend='Numpy'),
    # For regression, we don't need LoadAnnotations3D with bboxes
    # The gt_regression_target is already in data_info from the dataset
    # dict(type='LoadAnnotations3D', with_bbox=True),  # Not needed for regression
    # dict(type='Resize3D', scale=(128, 128, 128)),
    # dict(type='Normalize3D'),
    dict(
        type='PackRegressionInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'art_id', 'bmd',
                   'regression_target', 'gt_regression_target'))
]

train_dataloader = dict(
    batch_size=3,
    num_workers=1,
    persistent_workers=True,
    pin_memory=True,
    prefetch_factor=1,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/artillery_train_192x192x192_balanced.json',
        # ann_file='annotations/artillery_individual_train_6months.json',
        data_prefix=dict(img='images', binary=''),
        filter_cfg=dict(require_bmd=True, max_time_gap=6),
        pipeline=train_pipeline,
        backend_args=backend_args))

val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    pin_memory=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/artillery_val_192x192x192_balanced.json',
        # ann_file='annotations/artillery_individual_val_6months.json',
        data_prefix=dict(img='images', binary=''),
        test_mode=True,
        pipeline=test_pipeline,
        backend_args=backend_args))

test_dataloader = val_dataloader

val_evaluator = dict(
    type='RegressionMetric',
    metric_list=['mae', 'mse', 'rmse', 'r2'],
    collect_device='cpu')
test_evaluator = val_evaluator

# val_evaluator = dict(
#     type='MedicalMetric',
#     ann_file=data_root + 'annotations/artillery_val_6months.json',
#     metric='bbox',
#     format_only=False,
#     backend_args=backend_args)
# test_evaluator = val_evaluator
