_base_ = [
    '../_base_/datasets/artillery_regression.py',
    '../_base_/med_regression_runtime.py',
]

experiment_name = 'randFlip_192'

# Multi-task model for parallel BMD regression + diagnosis classification
model = dict(
    type='DeformableDETR3DRegression',  # Uses the same detector wrapper
    num_queries=1,
    num_feature_levels=4,
    with_box_refine=False,
    as_two_stage=False,
    data_preprocessor=dict(
        type='DetDataPreprocessor3D',
        mean=[-208.4],
        std=[387.97],
        pad_size_divisor=1),
    backbone=dict(
        type='ResNet3D',
        depth=50,
        num_stages=4,
        out_indices=(1, 2, 3),
        norm_cfg=dict(type='BN3d', requires_grad=False),
        norm_eval=True,
        style='pytorch'),
    neck=dict(
        type='ChannelMapper',
        in_channels=[512, 1024, 2048],
        kernel_size=1,
        out_channels=384,
        act_cfg=None,
        conv_cfg=dict(type='Conv3d'),
        norm_cfg=dict(type='GN', num_groups=32),
        num_outs=4),
    encoder=dict(
        num_layers=6,
        layer_cfg=dict(
            self_attn_cfg=dict(
                data_dim=3,
                embed_dims=384,
                batch_first=True),
            ffn_cfg=dict(
                embed_dims=384,
                feedforward_channels=1024,
                ffn_drop=0.1))),
    decoder=dict(
        num_layers=6,
        return_intermediate=True,
        layer_cfg=dict(
            self_attn_cfg=dict(
                embed_dims=384,
                num_heads=8,
                dropout=0.1,
                batch_first=True),
            cross_attn_cfg=dict(
                embed_dims=384,
                data_dim=3,
                batch_first=True),
            ffn_cfg=dict(
                embed_dims=384,
                feedforward_channels=1024,
                ffn_drop=0.1)),
        post_norm_cfg=None),
    positional_encoding=dict(
        num_feats=128,
        normalize=True,
        offset=-0.5),
    # Multi-task head performing BOTH classification AND regression
    bbox_head=dict(
        type='DeformableDETR3DMultiTaskHead',
        # Classification settings (diagnosis prediction)
        num_classes=3,  # e.g., normal, osteopenia, osteoporosis
        num_cls_fcs=2,
        loss_cls=dict(
            type='CrossEntropyLoss',
            reduction='mean',
            loss_weight=1.0),
        cls_loss_weight=1.0,  # Weight to balance classification loss
        # Regression settings (BMD prediction)
        num_reg_fcs=2,
        loss_reg=dict(
            type='MSELoss',
            reduction='mean',
            loss_weight=1.0),
        reg_loss_weight=1.0,  # Weight to balance regression loss
        # Common settings
        embed_dims=384,
        init_cfg=dict(type='Normal', std=0.02)),
    train_cfg=None,
    test_cfg=dict(max_per_img=1))

train_dataloader = dict(
    batch_size=8,
    num_workers=4,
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
    optimizer=dict(type='AdamW', lr=1e-5, weight_decay=1e-5),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            'backbone': dict(lr_mult=0.1),
            'sampling_offsets': dict(lr_mult=0.1),
            'reference_points': dict(lr_mult=0.1),
        }))

max_epochs = 5000
train_cfg = dict(
    type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=10)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[1000, 2000],
        gamma=0.5)
]

auto_scale_lr = dict(base_batch_size=8)

# Multi-task evaluator: uses BOTH classification and regression metrics
val_evaluator = [
    dict(
        type='ClassificationMetric',
        metric_list=['accuracy', 'precision', 'recall', 'f1', 'confusion_matrix'],
        average='macro',
        collect_device='cpu'),
    dict(
        type='RegressionMetric',
        metric_list=['mae', 'mse', 'rmse', 'r2'],
        collect_device='cpu'),
]
test_evaluator = val_evaluator
