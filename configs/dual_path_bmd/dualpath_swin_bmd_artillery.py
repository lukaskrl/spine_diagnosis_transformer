_base_ = [
    '../_base_/datasets/artillery_regression.py',
    '../_base_/med_regression_runtime.py',
]

experiment_name = 'dualpath_global_local_fusion'

# Working width of stage 2 and 3. The local Swin's last stage emits 768
# channels, the global Swin's four stages emit 96/192/384/768.
embed_dims = 384
num_classes = 3

# ---------------------------------------------------------------------------
# Stage 1: frozen vertebral localization.
# Weights come from a detector trained with configs/deformable_detr3d/
# deformable-detr_r50_verse2020.py; point `load_from` at that checkpoint.
# ---------------------------------------------------------------------------
localizer = dict(
    type='DeformableDETR3D',
    num_queries=300,          # as in the manuscript
    num_feature_levels=4,
    with_box_refine=False,
    as_two_stage=False,
    # The parent model has already normalized the volume.
    data_preprocessor=None,
    backbone=dict(
        type='ResNet3D',
        depth=50,
        num_stages=4,
        out_indices=(1, 2, 3),
        frozen_stages=4,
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
            self_attn_cfg=dict(data_dim=3, embed_dims=384, batch_first=True),
            ffn_cfg=dict(
                embed_dims=384, feedforward_channels=1024, ffn_drop=0.1))),
    decoder=dict(
        num_layers=6,
        return_intermediate=True,
        layer_cfg=dict(
            self_attn_cfg=dict(
                embed_dims=384, num_heads=8, dropout=0.1, batch_first=True),
            cross_attn_cfg=dict(
                embed_dims=384, data_dim=3, batch_first=True),
            ffn_cfg=dict(
                embed_dims=384, feedforward_channels=1024, ffn_drop=0.1)),
        post_norm_cfg=None),
    # 3D sine encoding needs embed_dims == 3 * num_feats.
    positional_encoding=dict(num_feats=128, normalize=True, offset=-0.5),
    bbox_head=dict(
        type='DeformableDETR3DHead',
        embed_dims=384,
        num_classes=26,       # C1-L5 label set of the VerSe config
        sync_cls_avg_factor=True,
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=2.0),
        loss_bbox=dict(type='L1Loss', loss_weight=5.0),
        loss_iou=dict(type='GIoULoss', loss_weight=2.0),
        single_object_per_class=False,
        init_cfg=dict(type='Normal', std=0.02)),
    train_cfg=None,
    test_cfg=dict(max_per_img=300))

# ---------------------------------------------------------------------------
# Stages 1 + 2 + 3
# ---------------------------------------------------------------------------
model = dict(
    type='DualPathBMDNet',
    data_preprocessor=dict(
        type='DetDataPreprocessor3D',
        mean=[-208.4],
        std=[387.97],
        pad_size_divisor=1),
    localizer=localizer,
    freeze_localizer=True,
    vertebra_source='localizer',
    voi_size=(64, 64, 64),    # local path resolution
    max_vertebrae=24,
    score_thr=0.3,
    min_vertebrae=1,
    # Global path: whole 192^3 volume. Only the two coarsest levels are
    # emitted -- the finer levels would dominate memory in the deformable
    # value tensor, and asking the backbone for levels the fusion never
    # consumes would leave their norm layers without gradient.
    global_backbone=dict(type='SwinTransformer3D', out_indices=(2, 3)),
    # Local path: one Swin per VOI batch
    local_backbone=dict(
        type='SwinTransformer3D', pretrain_vol_size=64, out_indices=(3, )),
    fusion=dict(
        type='DualPathFusion3D',
        embed_dims=embed_dims,
        global_in_channels=(384, 768),   # matches global_out_indices
        local_in_channels=768,           # Swin stage-3 channels
        num_heads=8,                     # M in the manuscript
        num_points=4,                    # K in the manuscript
        dropout=0.1,
        ffn_ratio=4,
        num_aggregator_layers=2,
        aggregator_num_heads=8),
    # Stage 3: dual-branch prediction
    bbox_head=dict(
        type='DeformableDETR3DMultiTaskHead',
        num_classes=num_classes,
        num_cls_fcs=2,
        loss_cls=dict(
            type='CrossEntropyLoss', reduction='mean', loss_weight=1.0),
        cls_loss_weight=1.0,
        num_reg_fcs=2,
        loss_reg=dict(type='MSELoss', reduction='mean', loss_weight=1.0),
        reg_loss_weight=1.0,
        embed_dims=embed_dims,
        init_cfg=dict(type='Normal', std=0.02)),
    train_cfg=None,
    test_cfg=dict(max_per_img=1))

train_dataloader = dict(batch_size=2, num_workers=2, persistent_workers=True)
val_dataloader = dict(batch_size=1, num_workers=1, persistent_workers=False)
test_dataloader = val_dataloader

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=1e-4, weight_decay=0.05),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            'global_backbone': dict(lr_mult=0.1),
            'local_backbone': dict(lr_mult=0.1),
            'sampling_offsets': dict(lr_mult=0.1),
        }))

max_epochs = 200
train_cfg = dict(
    type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[120, 170],
        gamma=0.1)
]

auto_scale_lr = dict(base_batch_size=24)

val_evaluator = [
    dict(
        type='ClassificationMetric',
        metric_list=['accuracy', 'precision', 'recall', 'f1',
                     'confusion_matrix'],
        average='macro',
        collect_device='cpu'),
    dict(
        type='RegressionMetric',
        metric_list=['mae', 'mse', 'rmse', 'r2'],
        collect_device='cpu'),
]
test_evaluator = val_evaluator
