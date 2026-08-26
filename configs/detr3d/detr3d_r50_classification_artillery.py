_base_ = [
    '../_base_/datasets/artillery_regression.py',  # You may need to create a classification dataset config
    '../_base_/med_classification_runtime.py'
]

experiment_name = 'classification_overfit_transform_weighted'

model = dict(
    type='DETR3DRegression',  # Can reuse DETR3DRegression detector
    num_queries=1,  # Use single query for image-level classification
    data_preprocessor=dict(
        type='DetDataPreprocessor3D',
        mean=[-208.4],
        std=[387.97],
        pad_size_divisor=1),
    backbone=dict(
        type='ResNet3D',
        depth=50,
        num_stages=4,
        out_indices=(3, ),
        frozen_stages=1,
        norm_cfg=dict(type='BN3d', requires_grad=False),
        norm_eval=True,
        style='pytorch'),
    neck=dict(
        type='ChannelMapper',
        in_channels=[2048],
        kernel_size=1,
        out_channels=384,
        act_cfg=None,
        conv_cfg=dict(type='Conv3d'),
        norm_cfg=None,
        num_outs=1),
    encoder=dict(
        num_layers=6,
        layer_cfg=dict(
            self_attn_cfg=dict(
                embed_dims=384,
                num_heads=8,
                dropout=0.1,
                batch_first=True),
            ffn_cfg=dict(
                embed_dims=384,
                feedforward_channels=2048,
                num_fcs=2,
                ffn_drop=0.1,
                act_cfg=dict(type='ReLU', inplace=True)))),
    decoder=dict(
        num_layers=6,
        layer_cfg=dict(
            self_attn_cfg=dict(
                embed_dims=384,
                num_heads=8,
                dropout=0.1,
                batch_first=True),
            cross_attn_cfg=dict(
                embed_dims=384,
                num_heads=8,
                dropout=0.1,
                batch_first=True),
            ffn_cfg=dict(
                embed_dims=384,
                feedforward_channels=2048,
                num_fcs=2,
                ffn_drop=0.1,
                act_cfg=dict(type='ReLU', inplace=True))),
        return_intermediate=True),
    positional_encoding=dict(num_feats=128, normalize=True),
    bbox_head=dict(
        type='DETR3DClassificationHead',  # Changed from DETR3DRegressionHead
        num_classes=3,  # Set to your number of classes
        embed_dims=384,
        num_cls_fcs=2,
        init_cfg=dict(type='Normal', std=0.02),
        loss_cls=dict(
            type='CrossEntropyLoss',
            reduction='mean',
            loss_weight=1.0,
            class_weight=[0.58, 0.98, 3.58])),  # Weights for each of the 3 classes
    train_cfg=None,
    test_cfg=dict(max_per_img=1))

train_dataloader = dict(
    batch_size=10,
    num_workers=1,
    persistent_workers=True,
    pin_memory=True,
)
val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=False,
    pin_memory=False,
)
test_dataloader = val_dataloader


optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=2e-6, weight_decay=5e-6, betas=(0.9, 0.999)),
    clip_grad=dict(max_norm=35.0, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            'backbone': dict(lr_mult=0.1),
        }))

max_epochs = 20000
train_cfg = dict(
    type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=10)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.01,
        by_epoch=True,
        begin=0,
        end=50),
    dict(
        type='CosineAnnealingLR',
        T_max=max_epochs - 50,
        by_epoch=True,
        begin=50,
        end=max_epochs,
        eta_min=1e-6)
]

auto_scale_lr = dict(base_batch_size=8)

# Evaluation metrics
val_evaluator = dict(
    type='ClassificationMetric',
    metric_list=['accuracy', 'precision', 'recall', 'f1', 'confusion_matrix'],
    average='macro',  # Options: 'macro', 'micro', 'weighted', or None for per-class
    collect_device='cpu')
test_evaluator = val_evaluator

