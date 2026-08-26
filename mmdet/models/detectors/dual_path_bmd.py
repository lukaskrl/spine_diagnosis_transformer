# Copyright (c) OpenMMLab. All rights reserved.
"""Thoracic-to-lumbar BMD estimation with dual-path global-local fusion.

Wires the three stages of the framework into one model:

Stage 1  a frozen 3D deformable DETR localizes vertebrae in the input volume;
         each detection yields a centroid and a volume-of-interest (VOI).
Stage 2  a global backbone encodes the whole volume while a local backbone
         encodes every VOI; :class:`DualPathFusion3D` lets each vertebra token
         query the global map through 3D deformable cross-attention and
         aggregates the result into one descriptor.
Stage 3  a multi-task head maps that descriptor to BMD and bone health class.

Deviations from the manuscript, deliberate and worth knowing:

- VOIs are cropped from the *input* volume rather than the original
  full-resolution scan, because the pipeline hands the model a single resampled
  volume. Cropping then resampling to ``voi_size`` keeps the dual-resolution
  structure but not the original HU sampling density.
- Stage 3 loss weighting is whatever ``bbox_head`` implements. The multi-task
  head in this repository uses fixed weights, not GradNorm.
"""
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import DetDataSample, SampleList
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from .base import BaseDetector


@MODELS.register_module()
class DualPathBMDNet(BaseDetector):
    """Dual-path global-local model for volume-level regression/classification.

    Args:
        global_backbone (dict): Backbone applied to the whole volume.
        local_backbone (dict): Backbone applied to each cropped VOI.
        fusion (dict): :class:`DualPathFusion3D` config.
        bbox_head (dict): Volume-level head, e.g.
            ``DeformableDETR3DMultiTaskHead``. It receives the fused descriptor
            shaped ``(1, B, 1, embed_dims)`` -- one "decoder layer", one query.
        localizer (dict, optional): Stage 1 detector config. Required when
            ``vertebra_source='localizer'``. Kept frozen and in eval mode.
        freeze_localizer (bool): Freeze Stage 1. Defaults to True; the
            manuscript uses it frozen.
        vertebra_source (str): Where vertebra boxes come from.

            - ``'localizer'``: run Stage 1 (the real pipeline).
            - ``'gt'``: read ``gt_instances.bboxes``. Useful for isolating
              Stage 2 from detector error, and for datasets that ship boxes.

        voi_size (tuple[int]): VOI resample size ``(D, H, W)``.
            Defaults to ``(64, 64, 64)``.
        max_vertebrae (int): Cap on vertebrae per volume. Slots beyond the
            number detected are padded and masked out. Defaults to 24 (C1-L5).
        score_thr (float): Keep detections above this score, but always keep at
            least ``min_vertebrae`` of them. Defaults to 0.3.
        min_vertebrae (int): Lower bound on kept detections, so a volume never
            reaches Stage 2 with zero tokens. Defaults to 1.
        global_out_indices (tuple[int], optional): Which global backbone levels
            to feed the fusion. Defaults to all of them.
    """

    def __init__(self,
                 global_backbone: ConfigType,
                 local_backbone: ConfigType,
                 fusion: ConfigType,
                 bbox_head: ConfigType,
                 localizer: OptConfigType = None,
                 freeze_localizer: bool = True,
                 vertebra_source: str = 'localizer',
                 voi_size: Tuple[int, int, int] = (64, 64, 64),
                 max_vertebrae: int = 24,
                 score_thr: float = 0.3,
                 min_vertebrae: int = 1,
                 global_out_indices: Optional[Tuple[int, ...]] = None,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(
            data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        if vertebra_source not in ('localizer', 'gt'):
            raise ValueError(
                f"vertebra_source must be 'localizer' or 'gt', got "
                f"{vertebra_source!r}")
        if vertebra_source == 'localizer' and localizer is None:
            raise ValueError(
                "vertebra_source='localizer' requires a `localizer` config")

        self.vertebra_source = vertebra_source
        self.voi_size = tuple(voi_size)
        self.max_vertebrae = max_vertebrae
        self.score_thr = score_thr
        self.min_vertebrae = min_vertebrae
        self.global_out_indices = (tuple(global_out_indices)
                                   if global_out_indices is not None else None)
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        self.global_backbone = MODELS.build(global_backbone)
        self.local_backbone = MODELS.build(local_backbone)
        self.fusion = MODELS.build(fusion)
        self.bbox_head = MODELS.build(bbox_head)

        self.localizer = None
        if localizer is not None:
            self.localizer = MODELS.build(localizer)
            self.freeze_localizer = freeze_localizer
            if freeze_localizer:
                self.localizer.eval()
                for p in self.localizer.parameters():
                    p.requires_grad = False
        else:
            self.freeze_localizer = False

    def train(self, mode: bool = True):
        """Keep a frozen Stage 1 in eval mode regardless of the parent's mode."""
        super().train(mode)
        if self.localizer is not None and self.freeze_localizer:
            self.localizer.eval()
        return self

    # -- Stage 1 ----------------------------------------------------------
    @torch.no_grad()
    def _detect_vertebrae(self, batch_inputs: Tensor,
                          batch_data_samples: SampleList) -> List[Tensor]:
        """Run the frozen localizer and return kept boxes per volume.

        Returns:
            list[Tensor]: one ``(n_i, 6)`` tensor of ``(x1,y1,z1,x2,y2,z2)``
            boxes in input-volume voxel coordinates per sample.
        """
        # Probe samples so the localizer's `add_pred_to_datasample` does not
        # write predictions into the caller's data samples.
        probes = [
            DetDataSample(metainfo=s.metainfo) for s in batch_data_samples
        ]
        results = self.localizer.predict(
            batch_inputs, probes, rescale=False)

        boxes = []
        for res in results:
            inst = res.pred_instances
            bb, scores = inst.bboxes, inst.scores
            order = scores.argsort(descending=True)
            bb, scores = bb[order], scores[order]
            keep = scores >= self.score_thr
            n_keep = int(keep.sum())
            # Never hand Stage 2 an empty token set.
            n_keep = max(min(self.min_vertebrae, bb.shape[0]), n_keep)
            boxes.append(bb[:min(n_keep, self.max_vertebrae)])
        return boxes

    def _gt_vertebrae(self, batch_data_samples: SampleList) -> List[Tensor]:
        """Read vertebra boxes from the annotations."""
        boxes = []
        for s in batch_data_samples:
            bb = s.gt_instances.bboxes
            bb = bb.tensor if hasattr(bb, 'tensor') else bb
            boxes.append(bb[:self.max_vertebrae])
        return boxes

    # -- VOI extraction ---------------------------------------------------
    def _crop_vois(self, volume: Tensor, boxes: Tensor) -> Tensor:
        """Crop and resample VOIs from one volume.

        Args:
            volume (Tensor): ``(C, D, H, W)``.
            boxes (Tensor): ``(n, 6)`` as ``(x1,y1,z1,x2,y2,z2)`` in voxels,
                where x indexes W, y indexes H and z indexes D.

        Returns:
            Tensor: ``(n, C, *voi_size)``.
        """
        _, d, h, w = volume.shape
        vois = []
        for box in boxes:
            x1, y1, z1, x2, y2, z2 = box.tolist()
            # Round outwards, clamp inside the volume, and guarantee >=1 voxel
            # in every axis so degenerate boxes cannot produce an empty crop.
            x1, x2 = int(max(0, min(x1, w - 1))), int(min(w, max(x2, 0) + 0.5))
            y1, y2 = int(max(0, min(y1, h - 1))), int(min(h, max(y2, 0) + 0.5))
            z1, z2 = int(max(0, min(z1, d - 1))), int(min(d, max(z2, 0) + 0.5))
            x2, y2, z2 = max(x2, x1 + 1), max(y2, y1 + 1), max(z2, z1 + 1)
            crop = volume[:, z1:z2, y1:y2, x1:x2]
            vois.append(
                F.interpolate(
                    crop[None],
                    size=self.voi_size,
                    mode='trilinear',
                    align_corners=False)[0])
        return torch.stack(vois)

    def _local_tokens(self, batch_inputs: Tensor,
                      boxes: List[Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
        """Encode every VOI into one token, padded to a dense batch.

        Returns:
            tuple: ``(tokens, reference_points, mask)`` of shapes
            ``(B, N, C)``, ``(B, N, 3)`` and ``(B, N)``, where ``N`` is the
            largest vertebra count in the batch. ``reference_points`` are box
            centroids as ``(x, y, z)`` normalized to ``[0, 1]``.
        """
        b = batch_inputs.shape[0]
        d, h, w = batch_inputs.shape[2:]
        # reference points are (x, y, z), normalized by (W, H, D)
        norm = batch_inputs.new_tensor([w, h, d])

        per_sample_tokens, per_sample_refs, counts = [], [], []
        for i in range(b):
            bb = boxes[i].to(batch_inputs.device).float()
            vois = self._crop_vois(batch_inputs[i], bb)
            feats = self.local_backbone(vois)
            feat = feats[-1] if isinstance(feats, (list, tuple)) else feats
            # (n, C, d, h, w) -> (n, C): one token per vertebra
            token = feat.flatten(2).mean(-1)
            centre = torch.stack([
                (bb[:, 0] + bb[:, 3]) / 2,
                (bb[:, 1] + bb[:, 4]) / 2,
                (bb[:, 2] + bb[:, 5]) / 2,
            ], dim=-1) / norm
            per_sample_tokens.append(token)
            per_sample_refs.append(centre.clamp(0.0, 1.0))
            counts.append(token.shape[0])

        n = max(counts)
        c = per_sample_tokens[0].shape[1]
        tokens = batch_inputs.new_zeros((b, n, c))
        refs = batch_inputs.new_zeros((b, n, 3))
        mask = batch_inputs.new_zeros((b, n), dtype=torch.bool)
        for i, (t, r) in enumerate(zip(per_sample_tokens, per_sample_refs)):
            k = t.shape[0]
            tokens[i, :k], refs[i, :k], mask[i, :k] = t, r, True
        return tokens, refs, mask

    # -- Stage 2 ----------------------------------------------------------
    def extract_feat(self, batch_inputs: Tensor) -> List[Tensor]:
        """Global path: encode the whole volume."""
        feats = self.global_backbone(batch_inputs)
        if not isinstance(feats, (list, tuple)):
            feats = [feats]
        feats = list(feats)
        if self.global_out_indices is not None:
            feats = [feats[i] for i in self.global_out_indices]
        return feats

    def _fuse(self, batch_inputs: Tensor,
              batch_data_samples: SampleList) -> Tensor:
        """Run stages 1-2 and return the head input ``(1, B, 1, embed_dims)``."""
        if self.vertebra_source == 'localizer':
            boxes = self._detect_vertebrae(batch_inputs, batch_data_samples)
        else:
            boxes = self._gt_vertebrae(batch_data_samples)

        global_feats = self.extract_feat(batch_inputs)
        tokens, refs, mask = self._local_tokens(batch_inputs, boxes)
        fused = self.fusion(global_feats, tokens, refs, mask)
        # The volume-level heads expect (num_layers, bs, num_queries, dims).
        return fused['cls_token'][None, :, None, :]

    # -- BaseDetector interface -------------------------------------------
    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        hidden_states = self._fuse(batch_inputs, batch_data_samples)
        return self.bbox_head.loss(
            hidden_states, batch_data_samples=batch_data_samples)

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        hidden_states = self._fuse(batch_inputs, batch_data_samples)
        predictions = self.bbox_head.predict(
            hidden_states, batch_data_samples=batch_data_samples)
        for sample, pred in zip(batch_data_samples, predictions):
            sample.pred_instances = pred
        return batch_data_samples

    def _forward(self, batch_inputs: Tensor,
                 batch_data_samples: SampleList) -> Dict[str, Tensor]:
        hidden_states = self._fuse(batch_inputs, batch_data_samples)
        return self.bbox_head(hidden_states)
