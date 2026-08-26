# Copyright (c) OpenMMLab. All rights reserved.
"""Stage 2 of the thoracic-to-lumbar BMD framework: dual-path feature fusion.

Two paths meet here. The *global* path has encoded the whole downsampled thoracic
volume into one or more feature maps ``F_G``; the *local* path has encoded each
vertebra volume-of-interest (VOI) into a single token ``z_L,i``. This module lets
every vertebra token query the global map through 3D deformable cross-attention,
anchored at that vertebra's own centroid, then aggregates the refined tokens into
one fixed-length vector via a class-token self-attention pass.

The cross-attention implements

    DAttn(z_q, p_q, F_G) = sum_m W_m [ sum_k A_mqk W'_m F_G(p_q + dp_mqk) ]

where ``z_q = W_q z_L,i``, ``p_q`` is the 3D reference point (the VOI centroid),
``dp_mqk`` are learnable sampling offsets and ``A_mqk`` are normalized attention
weights over ``M`` heads and ``K`` sampling points. It is evaluated by
:class:`MultiScaleDeformableAttention` in ``data_dim=3`` mode, whose
``value_proj``/``output_proj`` are the ``W'_m``/``W_m`` of the equation.

Conventions, which must match the rest of the 3D stack:

- feature maps are ``(B, C, D, H, W)`` and flatten in ``z, y, x`` order;
- ``spatial_shapes`` rows are ``(D, H, W)``;
- ``reference_points`` are ``(x, y, z)`` normalized to ``[0, 1]`` by ``(W, H, D)``.
"""
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from mmcv.cnn import build_norm_layer
from mmengine.model import BaseModule

from mmdet.registry import MODELS
from .transformer.deformable_attention import MultiScaleDeformableAttention
from .transformer.detr_layers import DetrTransformerEncoder


@MODELS.register_module()
class DualPathFusion3D(BaseModule):
    """Fuse global volume features with per-vertebra local tokens.

    Args:
        embed_dims (int): Working dimension of the fusion module.
            Defaults to 256.
        global_in_channels (Sequence[int]): Channel count of each global
            feature level handed in by the global backbone. One 1x1x1
            convolution per level projects it to ``embed_dims``.
        local_in_channels (int): Channel count of the local (per-VOI) tokens.
        num_heads (int): Attention heads ``M`` of the deformable
            cross-attention. Defaults to 8.
        num_points (int): Sampling points per head ``K``. Defaults to 4.
        dropout (float): Dropout used in attention and FFNs. Defaults to 0.1.
        ffn_ratio (int): Hidden expansion of the post-fusion FFN.
            Defaults to 4.
        num_aggregator_layers (int): Self-attention layers used to aggregate
            the refined vertebra tokens together with the class token.
            Defaults to 2.
        aggregator_num_heads (int): Heads of the aggregator self-attention.
            Defaults to 8.
        norm_cfg (dict): Norm layer config. Defaults to ``dict(type='LN')``.
        init_cfg (dict, optional): Initialization config.
    """

    def __init__(self,
                 embed_dims: int = 256,
                 global_in_channels: Sequence[int] = (768, ),
                 local_in_channels: int = 768,
                 num_heads: int = 8,
                 num_points: int = 4,
                 dropout: float = 0.1,
                 ffn_ratio: int = 4,
                 num_aggregator_layers: int = 2,
                 aggregator_num_heads: int = 8,
                 norm_cfg: dict = dict(type='LN'),
                 init_cfg: Optional[dict] = None) -> None:
        super().__init__(init_cfg=init_cfg)
        self.embed_dims = embed_dims
        self.global_in_channels = tuple(global_in_channels)
        self.num_levels = len(self.global_in_channels)

        # Global path: project every level to embed_dims, plus a per-level
        # embedding so the flattened value tensor stays level-aware.
        self.global_projs = nn.ModuleList([
            nn.Conv3d(c, embed_dims, kernel_size=1)
            for c in self.global_in_channels
        ])
        self.level_embed = nn.Parameter(
            torch.zeros(self.num_levels, embed_dims))

        # Local path: project each VOI token to the query content vector W_q.
        self.local_proj = nn.Linear(local_in_channels, embed_dims)

        # The 3D reference point is the only positional signal the query gets.
        # coordinate_to_encoding only supports 2D/4D coordinates, so the 3D
        # centroid is embedded with a small learned MLP instead.
        self.ref_point_proj = nn.Sequential(
            nn.Linear(3, embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
        )

        self.cross_attn = MultiScaleDeformableAttention(
            data_dim=3,
            embed_dims=embed_dims,
            num_heads=num_heads,
            num_levels=self.num_levels,
            num_points=num_points,
            dropout=dropout,
            batch_first=True)
        self.cross_attn_norm = build_norm_layer(norm_cfg, embed_dims)[1]

        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, embed_dims * ffn_ratio),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embed_dims * ffn_ratio, embed_dims),
            nn.Dropout(dropout),
        )
        self.ffn_norm = build_norm_layer(norm_cfg, embed_dims)[1]

        # Class-token aggregator over the refined vertebra tokens.
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dims))
        self.aggregator = DetrTransformerEncoder(
            num_layers=num_aggregator_layers,
            layer_cfg=dict(
                self_attn_cfg=dict(
                    embed_dims=embed_dims,
                    num_heads=aggregator_num_heads,
                    dropout=dropout,
                    batch_first=True),
                ffn_cfg=dict(
                    embed_dims=embed_dims,
                    feedforward_channels=embed_dims * ffn_ratio,
                    num_fcs=2,
                    ffn_drop=dropout,
                    act_cfg=dict(type='ReLU', inplace=True))))
        self.aggregator_norm = build_norm_layer(norm_cfg, embed_dims)[1]

    def init_weights(self) -> None:
        super().init_weights()
        nn.init.normal_(self.level_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def _flatten_global(self, global_feats: List[torch.Tensor]):
        """Flatten global feature levels into one value sequence.

        Returns:
            tuple: ``(value, spatial_shapes, level_start_index)`` where value
            has shape ``(B, sum(D*H*W), embed_dims)`` and ``spatial_shapes``
            rows are ``(D, H, W)``.
        """
        assert len(global_feats) == self.num_levels, (
            f'DualPathFusion3D was built for {self.num_levels} global level(s) '
            f'but got {len(global_feats)}')
        values, shapes = [], []
        for lvl, (feat, proj) in enumerate(zip(global_feats,
                                               self.global_projs)):
            feat = proj(feat)
            b, c, d, h, w = feat.shape
            # (B, C, D, H, W) -> (B, D*H*W, C), i.e. z, y, x order
            tokens = feat.flatten(2).transpose(1, 2)
            values.append(tokens + self.level_embed[lvl].view(1, 1, -1))
            shapes.append((d, h, w))
        value = torch.cat(values, dim=1)
        spatial_shapes = torch.as_tensor(
            shapes, dtype=torch.long, device=value.device)
        level_start_index = torch.cat((
            spatial_shapes.new_zeros((1, )),
            spatial_shapes.prod(1).cumsum(0)[:-1],
        ))
        return value, spatial_shapes, level_start_index

    def forward(self,
                global_feats: List[torch.Tensor],
                local_tokens: torch.Tensor,
                reference_points: torch.Tensor,
                local_mask: Optional[torch.Tensor] = None
                ) -> Dict[str, torch.Tensor]:
        """Fuse the two paths.

        Args:
            global_feats (List[Tensor]): Global feature maps, each
                ``(B, C_lvl, D, H, W)``.
            local_tokens (Tensor): Per-vertebra tokens ``(B, N, local_in)``.
            reference_points (Tensor): Vertebra centroids ``(B, N, 3)`` as
                ``(x, y, z)`` normalized to ``[0, 1]``.
            local_mask (Tensor, optional): ``(B, N)`` boolean, ``True`` where
                the slot holds a real vertebra. Padded slots are excluded from
                the aggregator's attention. Defaults to all-valid.

        Returns:
            dict: ``cls_token`` ``(B, embed_dims)`` -- the fixed-length
            thoracic descriptor -- and ``tokens`` ``(B, N, embed_dims)``, the
            refined per-vertebra tokens.
        """
        b, n, _ = local_tokens.shape
        if local_mask is None:
            local_mask = local_tokens.new_ones((b, n), dtype=torch.bool)

        value, spatial_shapes, level_start_index = self._flatten_global(
            global_feats)

        query = self.local_proj(local_tokens)
        query_pos = self.ref_point_proj(reference_points)
        # (B, N, num_levels, 3): the same centroid is sampled at every level
        ref = reference_points[:, :, None, :].expand(-1, -1, self.num_levels,
                                                     -1)

        query = self.cross_attn(
            query=query,
            value=value,
            identity=query,
            query_pos=query_pos,
            reference_points=ref,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index)
        query = self.cross_attn_norm(query)
        query = self.ffn_norm(query + self.ffn(query))

        # Zero out padded slots so they cannot leak into the aggregation.
        query = query * local_mask.unsqueeze(-1).to(query.dtype)

        cls_token = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls_token, query], dim=1)
        # DetrTransformerEncoder takes key_padding_mask with True = ignore.
        key_padding_mask = torch.cat(
            [local_mask.new_zeros((b, 1)), ~local_mask], dim=1)
        tokens = self.aggregator(
            query=tokens,
            query_pos=None,
            key_padding_mask=key_padding_mask)
        tokens = self.aggregator_norm(tokens)

        return dict(cls_token=tokens[:, 0], tokens=tokens[:, 1:])
