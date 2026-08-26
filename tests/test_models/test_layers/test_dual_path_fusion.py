# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for Stage 2 dual-path fusion.

These lock down the conventions the 3D stack depends on -- ``(x, y, z)``
reference points normalized by ``(W, H, D)``, ``(D, H, W)`` spatial shapes, and
padding masks that genuinely exclude padded vertebra slots. Each check is paired
with a control that would fail if the behaviour were accidental.
"""
from unittest import TestCase

import torch
from mmengine.registry import init_default_scope

from mmdet.models.layers import DualPathFusion3D
from mmdet.models.layers.transformer.deformable_attention import \
    multi_scale_deformable_attn_pytorch3D
from mmdet.registry import MODELS


def _fusion(**kwargs):
    cfg = dict(
        embed_dims=64,
        global_in_channels=(16, 32),
        local_in_channels=24,
        num_heads=4,
        num_points=4,
        num_aggregator_layers=2,
        aggregator_num_heads=4)
    cfg.update(kwargs)
    m = DualPathFusion3D(**cfg)
    m.init_weights()
    return m


class TestDeformableSampling3D(TestCase):
    """The axis convention the fusion module relies on."""

    def test_reference_points_are_xyz_over_whd(self):
        torch.manual_seed(0)
        d, h, w = 4, 6, 8  # deliberately unequal
        zz, yy, xx = torch.meshgrid((torch.arange(d) + .5) / d,
                                    (torch.arange(h) + .5) / h,
                                    (torch.arange(w) + .5) / w,
                                    indexing='ij')
        # each "channel" of the value map is that voxel's own (x, y, z)
        value = torch.stack([xx, yy, zz], -1).reshape(1, d * h * w, 1, 3)
        shapes = torch.tensor([[d, h, w]])
        # Sample strictly inside the voxel-centre range [0.5/n, 1-0.5/n] of the
        # *coarsest* axis. Outside it grid_sample interpolates against the zero
        # padding, so the identity below would not hold.
        margin = 0.5 / min(d, h, w)
        pts = torch.rand(1, 8, 3) * (1 - 2 * margin) + margin
        loc = pts[:, :, None, None, None, :]
        weights = torch.ones(1, 8, 1, 1, 1)

        out = multi_scale_deformable_attn_pytorch3D(value, shapes, loc, weights)
        self.assertLess((out.squeeze(0) - pts[0]).abs().max().item(), 1e-4)

        # control: reversing the axes must NOT still land on the same voxel
        rev = multi_scale_deformable_attn_pytorch3D(value, shapes,
                                                    loc.flip(-1), weights)
        self.assertGreater((rev.squeeze(0) - pts[0]).abs().max().item(), 0.1)


class TestDualPathFusion3D(TestCase):

    def setUp(self):
        torch.manual_seed(0)
        self.fusion = _fusion()
        self.globals = [
            torch.randn(1, 16, 6, 5, 4),
            torch.randn(1, 32, 3, 3, 2),
        ]

    def test_output_shapes(self):
        out = self.fusion(self.globals, torch.randn(1, 3, 24),
                          torch.rand(1, 3, 3))
        self.assertEqual(tuple(out['cls_token'].shape), (1, 64))
        self.assertEqual(tuple(out['tokens'].shape), (1, 3, 64))

    def test_all_parameters_receive_gradient(self):
        out = self.fusion(self.globals, torch.randn(1, 4, 24),
                          torch.rand(1, 4, 3))
        out['cls_token'].sum().backward()
        missing = [
            n for n, p in self.fusion.named_parameters() if p.grad is None
        ]
        self.assertEqual(missing, [])

    def test_padded_slots_are_excluded(self):
        self.fusion.eval()
        tok, ref = torch.randn(1, 3, 24), torch.rand(1, 3, 3)
        with torch.no_grad():
            tight = self.fusion(self.globals, tok, ref,
                                torch.ones(1, 3, dtype=torch.bool))
            # pad with large garbage the mask must suppress
            pad_tok = torch.cat([tok, torch.randn(1, 3, 24) * 50], 1)
            pad_ref = torch.cat([ref, torch.rand(1, 3, 3)], 1)
            mask = torch.tensor([[True] * 3 + [False] * 3])
            padded = self.fusion(self.globals, pad_tok, pad_ref, mask)
            unmasked = self.fusion(self.globals, pad_tok, pad_ref,
                                   torch.ones(1, 6, dtype=torch.bool))

        self.assertLess(
            (tight['cls_token'] - padded['cls_token']).abs().max().item(), 1e-5)
        # control: the same garbage, unmasked, must move the descriptor
        self.assertGreater(
            (tight['cls_token'] - unmasked['cls_token']).abs().max().item(),
            1e-3)

    def test_descriptor_depends_on_centroid(self):
        """Fusion must be spatially grounded at the vertebra centroid."""
        self.fusion.eval()
        tok = torch.randn(1, 3, 24)
        ref_a = torch.tensor([[[.2, .2, .2], [.5, .5, .5], [.8, .8, .8]]])
        ref_b = ref_a.clone()
        ref_b[0, 0] = torch.tensor([.9, .1, .7])
        with torch.no_grad():
            a = self.fusion(self.globals, tok, ref_a)['cls_token']
            b = self.fusion(self.globals, tok, ref_b)['cls_token']
        self.assertGreater((a - b).abs().max().item(), 1e-4)

    def test_rejects_wrong_number_of_global_levels(self):
        with self.assertRaises(AssertionError):
            self.fusion(self.globals[:1], torch.randn(1, 2, 24),
                        torch.rand(1, 2, 3))


class TestDualPathBMDNetGeometry(TestCase):
    """VOI cropping and centroid normalization."""

    def setUp(self):
        init_default_scope('mmdet')
        self.net = MODELS.build(
            dict(
                type='DualPathBMDNet',
                vertebra_source='gt',
                voi_size=(8, 8, 8),
                global_backbone=dict(
                    type='SwinTransformer3D', out_indices=(3, )),
                local_backbone=dict(
                    type='SwinTransformer3D',
                    pretrain_vol_size=8,
                    out_indices=(3, )),
                fusion=dict(
                    type='DualPathFusion3D',
                    embed_dims=32,
                    global_in_channels=(768, ),
                    local_in_channels=768,
                    num_heads=4,
                    num_points=2),
                bbox_head=dict(
                    type='DeformableDETR3DMultiTaskHead',
                    num_classes=3,
                    embed_dims=32)))
        # non-cubic volume, zero except one marked block
        self.d, self.h, self.w = 10, 12, 16
        self.vol = torch.zeros(1, self.d, self.h, self.w)
        self.z0, self.z1 = 2, 5
        self.y0, self.y1 = 7, 10
        self.x0, self.x1 = 11, 15
        self.vol[:, self.z0:self.z1, self.y0:self.y1, self.x0:self.x1] = 1.0
        self.box = torch.tensor(
            [[self.x0, self.y0, self.z0, self.x1, self.y1, self.z1]],
            dtype=torch.float32)

    def test_voi_reads_the_boxed_region(self):
        voi = self.net._crop_vois(self.vol, self.box)
        self.assertEqual(tuple(voi.shape), (1, 1, 8, 8, 8))
        self.assertAlmostEqual(voi.min().item(), 1.0, places=5)

    def test_voi_over_empty_space_is_empty(self):
        empty = torch.tensor([[0, 0, 6, 4, 4, 9]], dtype=torch.float32)
        self.assertLess(
            self.net._crop_vois(self.vol, empty).abs().max().item(), 1e-6)

    def test_axis_swapped_box_misses_the_block(self):
        """Control: (x,y,z) and (z,y,x) must not be interchangeable."""
        swapped = torch.tensor(
            [[self.z0, self.y0, self.x0, self.z1, self.y1, self.x1]],
            dtype=torch.float32)
        self.assertLess(
            self.net._crop_vois(self.vol, swapped).min().item(), 0.5)

    def test_degenerate_box_still_yields_a_voi(self):
        flat = torch.tensor([[5, 5, 5, 5, 5, 5]], dtype=torch.float32)
        self.assertEqual(
            tuple(self.net._crop_vois(self.vol, flat).shape), (1, 1, 8, 8, 8))

    def test_centroid_normalised_by_whd(self):
        _, refs, mask = self.net._local_tokens(self.vol[None], [self.box])
        expect = torch.tensor([(self.x0 + self.x1) / 2 / self.w,
                               (self.y0 + self.y1) / 2 / self.h,
                               (self.z0 + self.z1) / 2 / self.d])
        self.assertLess((refs[0, 0] - expect).abs().max().item(), 1e-6)
        self.assertTrue(bool(mask[0, 0]))

    def test_ragged_batch_is_padded_and_masked(self):
        vol2 = torch.stack([self.vol, self.vol])
        boxes = [self.box, torch.cat([self.box, self.box + 1])]
        tokens, refs, mask = self.net._local_tokens(vol2, boxes)
        self.assertEqual(tokens.shape[:2], (2, 2))
        self.assertEqual(refs.shape, (2, 2, 3))
        self.assertListEqual(mask.tolist(), [[True, False], [True, True]])
        # padded slot must be zeroed, not left as garbage
        self.assertEqual(tokens[0, 1].abs().max().item(), 0.0)
