import warnings
from collections import OrderedDict
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks.transformer import FFN, build_dropout
from mmengine.logging import MMLogger
from mmengine.model import BaseModule, ModuleList
from mmengine.model.weight_init import (constant_init, trunc_normal_,
                                        trunc_normal_init)
from mmengine.runner.checkpoint import CheckpointLoader

from mmdet.registry import MODELS


def to_3tuple(x):
    if isinstance(x, tuple):
        assert len(x) in (1, 3)
        return (x[0], x[0], x[0]) if len(x) == 1 else x
    return (x, x, x)


class AdaptivePadding3D(nn.Module):
    """Apply 3D padding so that input gets fully covered by the filter.

    Supports modes:
    - 'same': symmetric padding around tensor
    - 'corner': pad zeros to end on each spatial dim
    """

    def __init__(self, kernel_size=1, stride=1, dilation=1, padding='corner'):
        super().__init__()
        assert padding in ('same', 'corner')
        self.kernel_size = to_3tuple(kernel_size)
        self.stride = to_3tuple(stride)
        self.dilation = to_3tuple(dilation)
        self.padding = padding

    def get_pad_shape(self, input_shape):
        in_d, in_h, in_w = input_shape
        k_d, k_h, k_w = self.kernel_size
        s_d, s_h, s_w = self.stride
        d_d, d_h, d_w = self.dilation
        out_d = (in_d + s_d - 1) // s_d
        out_h = (in_h + s_h - 1) // s_h
        out_w = (in_w + s_w - 1) // s_w
        pad_d = max((out_d - 1) * s_d + (k_d - 1) * d_d + 1 - in_d, 0)
        pad_h = max((out_h - 1) * s_h + (k_h - 1) * d_h + 1 - in_h, 0)
        pad_w = max((out_w - 1) * s_w + (k_w - 1) * d_w + 1 - in_w, 0)
        return pad_d, pad_h, pad_w

    def forward(self, x):
        pad_d, pad_h, pad_w = self.get_pad_shape(x.size()[-3:])
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            if self.padding == 'corner':
                x = F.pad(x, [0, pad_w, 0, pad_h, 0, pad_d])
            else:  # same
                x = F.pad(
                    x,
                    [
                        pad_w // 2,
                        pad_w - pad_w // 2,
                        pad_h // 2,
                        pad_h - pad_h // 2,
                        pad_d // 2,
                        pad_d - pad_d // 2,
                    ],
                )
        return x


class PatchEmbed3D(BaseModule):
    """Volume to Patch Embedding using Conv3d."""

    def __init__(
        self,
        in_channels: int = 1,
        embed_dims: int = 96,
        kernel_size: int = 4,
        stride: int = 4,
        padding: str = 'corner',
        dilation: int = 1,
        bias: bool = True,
        norm_cfg: dict | None = dict(type='LN'),
        input_size: int | tuple | None = None,
        init_cfg: dict | None = None,
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        self.embed_dims = embed_dims
        if stride is None:
            stride = kernel_size
        kernel_size = to_3tuple(kernel_size)
        stride = to_3tuple(stride)
        dilation = to_3tuple(dilation)

        if isinstance(padding, str):
            self.adap_padding = AdaptivePadding3D(
                kernel_size=kernel_size, stride=stride, dilation=dilation, padding=padding
            )
            padding_val = 0
        else:
            self.adap_padding = None
            padding_val = padding

        self.projection = nn.Conv3d(
            in_channels=in_channels,
            out_channels=embed_dims,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding_val,
            dilation=dilation,
            bias=bias,
        )

        if norm_cfg is not None:
            self.norm = build_norm_layer(norm_cfg, embed_dims)[1]
        else:
            self.norm = None

        # Pre-compute output size for absolute position embedding
        if input_size is not None:
            input_size = to_3tuple(input_size)
            self.init_input_size = input_size
            if self.adap_padding is not None:
                pad_d, pad_h, pad_w = self.adap_padding.get_pad_shape(input_size)
                input_size = (input_size[0] + pad_d, input_size[1] + pad_h, input_size[2] + pad_w)
            d_out = (input_size[0] + 2 * 0 - dilation[0] * (kernel_size[0] - 1) - 1) // stride[0] + 1
            h_out = (input_size[1] + 2 * 0 - dilation[1] * (kernel_size[1] - 1) - 1) // stride[1] + 1
            w_out = (input_size[2] + 2 * 0 - dilation[2] * (kernel_size[2] - 1) - 1) // stride[2] + 1
            self.init_out_size = (d_out, h_out, w_out)
        else:
            self.init_input_size = None
            self.init_out_size = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        if self.adap_padding is not None:
            x = self.adap_padding(x)
        x = self.projection(x)
        out_size = (x.shape[2], x.shape[3], x.shape[4])
        x = x.flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x, out_size


class PatchMerging3D(BaseModule):
    """Merge 3D patches by grouping 2x2x2 neighborhoods.

    Concatenate features of 8 neighboring tokens and reduce channels via a Linear layer.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple = 2,
        stride: int | tuple | None = None,
        padding: int | tuple | str = 'corner',
        dilation: int | tuple = 1,
        bias: bool = False,
        norm_cfg: dict | None = dict(type='LN'),
        init_cfg: dict | None = None,
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        if stride is None:
            stride = kernel_size
        self.kernel_size = to_3tuple(kernel_size)
        self.stride = to_3tuple(stride)
        self.dilation = to_3tuple(dilation)
        if isinstance(padding, str):
            self.adap_padding = AdaptivePadding3D(
                kernel_size=self.kernel_size, stride=self.stride, dilation=self.dilation, padding=padding
            )
        else:
            self.adap_padding = None

        sample_dim = self.kernel_size[0] * self.kernel_size[1] * self.kernel_size[2] * in_channels

        if norm_cfg is not None:
            self.norm = build_norm_layer(norm_cfg, sample_dim)[1]
        else:
            self.norm = None

        self.reduction = nn.Linear(sample_dim, out_channels, bias=bias)
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor, dhw_shape: tuple[int, int, int]):
        B, L, C = x.shape
        D, H, W = dhw_shape
        assert L == D * H * W, 'input feature has wrong size'
        x = x.view(B, D, H, W, C)

        # pad to multiples of kernel size when needed
        kd, kh, kw = self.kernel_size
        sd, sh, sw = self.stride
        pd = (kd - D % kd) % kd
        ph = (kh - H % kh) % kh
        pw = (kw - W % kw) % kw
        if self.adap_padding is not None:
            # Use same scheme as PatchEmbed3D
            x = x.permute(0, 4, 1, 2, 3).contiguous()
            x = self.adap_padding(x)
            x = x.permute(0, 2, 3, 4, 1).contiguous()
            D, H, W = x.shape[1], x.shape[2], x.shape[3]
        elif pd > 0 or ph > 0 or pw > 0:
            x = F.pad(x.permute(0, 4, 1, 2, 3), (0, pw, 0, ph, 0, pd)).permute(0, 2, 3, 4, 1)
            D, H, W = x.shape[1], x.shape[2], x.shape[3]

        # extract 2x2x2 neighborhoods
        x0 = x[:, 0::2, 0::2, 0::2, :]
        x1 = x[:, 0::2, 0::2, 1::2, :]
        x2 = x[:, 0::2, 1::2, 0::2, :]
        x3 = x[:, 0::2, 1::2, 1::2, :]
        x4 = x[:, 1::2, 0::2, 0::2, :]
        x5 = x[:, 1::2, 0::2, 1::2, :]
        x6 = x[:, 1::2, 1::2, 0::2, :]
        x7 = x[:, 1::2, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3, x4, x5, x6, x7], dim=-1)

        x = x.view(B, -1, x.shape[-1])
        if self.norm is not None:
            x = self.norm(x)
        x = self.reduction(x)
        out_dhw = (D // 2, H // 2, W // 2)
        return x, out_dhw


class WindowMSA3D(BaseModule):
    """Window based multi-head self-attention (3D) with relative position bias."""

    def __init__(
        self,
        embed_dims: int,
        num_heads: int,
        window_size: tuple[int, int, int],
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        attn_drop_rate: float = 0.0,
        proj_drop_rate: float = 0.0,
        init_cfg=None,
    ):
        super().__init__()
        self.embed_dims = embed_dims
        self.window_size = window_size  # Wd, Wh, Ww
        self.num_heads = num_heads
        head_dim = embed_dims // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.init_cfg = init_cfg

        Wd, Wh, Ww = self.window_size
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * Wd - 1) * (2 * Wh - 1) * (2 * Ww - 1), num_heads)
        )

        # get pair-wise relative position index for each token inside the window
        coords_d = torch.arange(Wd)
        coords_h = torch.arange(Wh)
        coords_w = torch.arange(Ww)
        coords = torch.stack(torch.meshgrid(coords_d, coords_h, coords_w, indexing='ij'))  # 3, Wd,Wh,Ww
        coords_flatten = torch.flatten(coords, 1)  # 3, N
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 3, N, N
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # N, N, 3
        relative_coords[:, :, 0] += Wd - 1
        relative_coords[:, :, 1] += Wh - 1
        relative_coords[:, :, 2] += Ww - 1
        relative_coords[:, :, 0] *= (2 * Wh - 1) * (2 * Ww - 1)
        relative_coords[:, :, 1] *= (2 * Ww - 1)
        relative_position_index = relative_coords.sum(-1)  # N, N
        self.register_buffer('relative_position_index', relative_position_index)

        self.qkv = nn.Linear(embed_dims, embed_dims * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop_rate)
        self.proj = nn.Linear(embed_dims, embed_dims)
        self.proj_drop = nn.Dropout(proj_drop_rate)
        self.softmax = nn.Softmax(dim=-1)

    def init_weights(self):
        trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x, mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(N, N, -1).permute(2, 0, 1).contiguous()  # nH, N, N
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class ShiftWindowMSA3D(BaseModule):
    def __init__(
        self,
        embed_dims,
        num_heads,
        window_size,
        shift_size=0,
        qkv_bias=True,
        qk_scale=None,
        attn_drop_rate=0.0,
        proj_drop_rate=0.0,
        dropout_layer=dict(type='DropPath', drop_prob=0.0),
        init_cfg=None,
    ):
        super().__init__(init_cfg)
        self.window_size = window_size if isinstance(window_size, int) else window_size
        self.window_size = self.window_size if isinstance(self.window_size, tuple) else (self.window_size, self.window_size, self.window_size)
        self.shift_size = shift_size if isinstance(shift_size, tuple) else (shift_size, shift_size, shift_size)
        wd, wh, ww = self.window_size
        sd, sh, sw = self.shift_size
        assert 0 <= sd < wd and 0 <= sh < wh and 0 <= sw < ww

        self.w_msa = WindowMSA3D(
            embed_dims=embed_dims,
            num_heads=num_heads,
            window_size=self.window_size,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop_rate=attn_drop_rate,
            proj_drop_rate=proj_drop_rate,
            init_cfg=None,
        )
        self.drop = build_dropout(dropout_layer)

    def window_partition(self, x):
        # x: (B, D, H, W, C)
        B, D, H, W, C = x.shape
        wd, wh, ww = self.window_size
        x = x.view(B, D // wd, wd, H // wh, wh, W // ww, ww, C)
        windows = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, wd, wh, ww, C)
        return windows

    def window_reverse(self, windows, D, H, W):
        # windows: (num_windows*B, wd, wh, ww, C)
        wd, wh, ww = self.window_size
        B = int(windows.shape[0] / (D * H * W / wd / wh / ww))
        x = windows.view(B, D // wd, H // wh, W // ww, wd, wh, ww, -1)
        x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(B, D, H, W, -1)
        return x

    def forward(self, query, dhw_shape):
        B, L, C = query.shape
        D, H, W = dhw_shape
        assert L == D * H * W, 'input feature has wrong size'
        query = query.view(B, D, H, W, C)

        # pad
        wd, wh, ww = self.window_size
        pd = (wd - D % wd) % wd
        ph = (wh - H % wh) % wh
        pw = (ww - W % ww) % ww
        if pd > 0 or ph > 0 or pw > 0:
            query = F.pad(query, (0, 0, 0, pw, 0, ph, 0, pd))
        D_pad, H_pad, W_pad = query.shape[1], query.shape[2], query.shape[3]

        sd, sh, sw = self.shift_size
        if sd > 0 or sh > 0 or sw > 0:
            shifted_query = torch.roll(query, shifts=(-sd, -sh, -sw), dims=(1, 2, 3))

            img_mask = torch.zeros((1, D_pad, H_pad, W_pad, 1), device=query.device)
            d_slices = (slice(0, -wd), slice(-wd, -sd), slice(-sd, None))
            h_slices = (slice(0, -wh), slice(-wh, -sh), slice(-sh, None))
            w_slices = (slice(0, -ww), slice(-ww, -sw), slice(-sw, None))
            cnt = 0
            for d in d_slices:
                for h in h_slices:
                    for w in w_slices:
                        img_mask[:, d, h, w, :] = cnt
                        cnt += 1

            mask_windows = self.window_partition(img_mask)
            mask_windows = mask_windows.view(-1, wd * wh * ww)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            shifted_query = query
            attn_mask = None

        # partition
        query_windows = self.window_partition(shifted_query)
        query_windows = query_windows.view(-1, wd * wh * ww, C)

        # attention
        attn_windows = self.w_msa(query_windows, mask=attn_mask)
        attn_windows = attn_windows.view(-1, wd, wh, ww, C)

        # merge
        shifted_x = self.window_reverse(attn_windows, D_pad, H_pad, W_pad)
        if sd > 0 or sh > 0 or sw > 0:
            x = torch.roll(shifted_x, shifts=(sd, sh, sw), dims=(1, 2, 3))
        else:
            x = shifted_x

        if pd > 0 or ph > 0 or pw > 0:
            x = x[:, :D, :H, :W, :].contiguous()

        x = x.view(B, D * H * W, C)
        x = self.drop(x)
        return x


class SwinBlock3D(BaseModule):
    def __init__(
        self,
        embed_dims,
        num_heads,
        feedforward_channels,
        window_size=7,
        shift=False,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        act_cfg=dict(type='GELU'),
        norm_cfg=dict(type='LN'),
        with_cp=False,
        init_cfg=None,
    ):
        super().__init__()
        self.with_cp = with_cp
        self.norm1 = build_norm_layer(norm_cfg, embed_dims)[1]
        self.attn = ShiftWindowMSA3D(
            embed_dims=embed_dims,
            num_heads=num_heads,
            window_size=window_size,
            shift_size=window_size // 2 if shift else 0,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop_rate=attn_drop_rate,
            proj_drop_rate=drop_rate,
            dropout_layer=dict(type='DropPath', drop_prob=drop_path_rate),
            init_cfg=None,
        )
        self.norm2 = build_norm_layer(norm_cfg, embed_dims)[1]
        self.ffn = FFN(
            embed_dims=embed_dims,
            feedforward_channels=feedforward_channels,
            num_fcs=2,
            ffn_drop=drop_rate,
            dropout_layer=dict(type='DropPath', drop_prob=drop_path_rate),
            act_cfg=act_cfg,
            add_identity=True,
            init_cfg=None,
        )

    def forward(self, x, dhw_shape):
        def _inner_forward(x):
            identity = x
            x = self.norm1(x)
            x = self.attn(x, dhw_shape)
            x = x + identity
            identity = x
            x = self.norm2(x)
            x = self.ffn(x, identity=identity)
            return x

        if self.with_cp and x.requires_grad:
            x = cp.checkpoint(_inner_forward, x)
        else:
            x = _inner_forward(x)
        return x


class SwinBlockSequence3D(BaseModule):
    def __init__(
        self,
        embed_dims,
        num_heads,
        feedforward_channels,
        depth,
        window_size=7,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        downsample=None,
        act_cfg=dict(type='GELU'),
        norm_cfg=dict(type='LN'),
        with_cp=False,
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)
        if isinstance(drop_path_rate, list):
            drop_path_rates = drop_path_rate
            assert len(drop_path_rates) == depth
        else:
            drop_path_rates = [deepcopy(drop_path_rate) for _ in range(depth)]

        self.blocks = ModuleList()
        for i in range(depth):
            block = SwinBlock3D(
                embed_dims=embed_dims,
                num_heads=num_heads,
                feedforward_channels=feedforward_channels,
                window_size=window_size,
                shift=False if i % 2 == 0 else True,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop_rate=drop_rate,
                attn_drop_rate=attn_drop_rate,
                drop_path_rate=drop_path_rates[i],
                act_cfg=act_cfg,
                norm_cfg=norm_cfg,
                with_cp=with_cp,
                init_cfg=None,
            )
            self.blocks.append(block)

        self.downsample = downsample

    def forward(self, x, dhw_shape):
        for block in self.blocks:
            x = block(x, dhw_shape)

        if self.downsample is not None:
            x_down, down_dhw_shape = self.downsample(x, dhw_shape)
            return x_down, down_dhw_shape, x, dhw_shape
        else:
            return x, dhw_shape, x, dhw_shape


@MODELS.register_module()
class SwinTransformer3D(BaseModule):
    def __init__(
        self,
        pretrain_vol_size=64,
        in_channels=1,
        embed_dims=96,
        patch_size=4,
        window_size=7,
        mlp_ratio=4,
        depths=(2, 2, 6, 2),
        num_heads=(3, 6, 12, 24),
        strides=(4, 2, 2, 2),
        out_indices=(0, 1, 2, 3),
        qkv_bias=True,
        qk_scale=None,
        patch_norm=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        use_abs_pos_embed=False,
        act_cfg=dict(type='GELU'),
        norm_cfg=dict(type='LN'),
        with_cp=False,
        pretrained=None,
        convert_weights=False,
        frozen_stages=-1,
        init_cfg=None,
    ):
        self.convert_weights = convert_weights
        self.frozen_stages = frozen_stages
        if isinstance(pretrain_vol_size, int):
            pretrain_vol_size = to_3tuple(pretrain_vol_size)
        elif isinstance(pretrain_vol_size, tuple):
            if len(pretrain_vol_size) == 1:
                pretrain_vol_size = to_3tuple(pretrain_vol_size[0])
            assert len(pretrain_vol_size) == 3, (
                f'The size of volume should have length 1 or 3, but got {len(pretrain_vol_size)}'
            )

        assert not (init_cfg and pretrained), 'init_cfg and pretrained cannot be specified at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, please use "init_cfg" instead')
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is None:
            self.init_cfg = init_cfg
        else:
            raise TypeError('pretrained must be a str or None')

        super().__init__(init_cfg=init_cfg)

        num_layers = len(depths)
        self.out_indices = out_indices
        self.use_abs_pos_embed = use_abs_pos_embed

        # Use non-overlapping patch embed: stride must equal kernel size
        assert strides[0] == patch_size, 'Use non-overlapping patch embed.'

        self.patch_embed = PatchEmbed3D(
            in_channels=in_channels,
            embed_dims=embed_dims,
            kernel_size=patch_size,
            stride=strides[0],
            norm_cfg=norm_cfg if patch_norm else None,
            init_cfg=None,
        )

        if self.use_abs_pos_embed:
            Dp, Hp, Wp = (
                pretrain_vol_size[0] // patch_size,
                pretrain_vol_size[1] // patch_size,
                pretrain_vol_size[2] // patch_size,
            )
            num_patches = Dp * Hp * Wp
            self.absolute_pos_embed = nn.Parameter(torch.zeros((1, num_patches, embed_dims)))

        self.drop_after_pos = nn.Dropout(p=drop_rate)

        total_depth = sum(depths)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, total_depth)]

        self.stages = ModuleList()
        in_chans = embed_dims
        for i in range(num_layers):
            if i < num_layers - 1:
                downsample = PatchMerging3D(
                    in_channels=in_chans,
                    out_channels=2 * in_chans,
                    stride=strides[i + 1],
                    norm_cfg=norm_cfg if patch_norm else None,
                    init_cfg=None,
                )
            else:
                downsample = None

            stage = SwinBlockSequence3D(
                embed_dims=in_chans,
                num_heads=num_heads[i],
                feedforward_channels=mlp_ratio * in_chans,
                depth=depths[i],
                window_size=window_size,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop_rate=drop_rate,
                attn_drop_rate=attn_drop_rate,
                drop_path_rate=dpr[sum(depths[:i]) : sum(depths[: i + 1])],
                downsample=downsample,
                act_cfg=act_cfg,
                norm_cfg=norm_cfg,
                with_cp=with_cp,
                init_cfg=None,
            )
            self.stages.append(stage)
            if downsample is not None:
                in_chans = downsample.out_channels

        self.num_features = [int(embed_dims * 2 ** i) for i in range(num_layers)]
        for i in out_indices:
            layer = build_norm_layer(norm_cfg, self.num_features[i])[1]
            self.add_module(f'norm{i}', layer)

    def train(self, mode: bool = True):
        super().train(mode)
        self._freeze_stages()

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            self.patch_embed.eval()
            for p in self.patch_embed.parameters():
                p.requires_grad = False
            if self.use_abs_pos_embed:
                self.absolute_pos_embed.requires_grad = False
            self.drop_after_pos.eval()

        for i in range(1, self.frozen_stages + 1):
            if (i - 1) in self.out_indices:
                norm_layer = getattr(self, f'norm{i-1}')
                norm_layer.eval()
                for p in norm_layer.parameters():
                    p.requires_grad = False
            m = self.stages[i - 1]
            m.eval()
            for p in m.parameters():
                p.requires_grad = False

    def init_weights(self):
        logger = MMLogger.get_current_instance()
        if self.init_cfg is None:
            logger.warn(f'No pre-trained weights for {self.__class__.__name__}, training start from scratch')
            if self.use_abs_pos_embed:
                trunc_normal_(self.absolute_pos_embed, std=0.02)
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    trunc_normal_init(m, std=0.02, bias=0.0)
                elif isinstance(m, nn.LayerNorm):
                    constant_init(m, 1.0)
        else:
            assert 'checkpoint' in self.init_cfg, (
                'Only support specify `Pretrained` in `init_cfg` in SwinTransformer3D'
            )
            ckpt = CheckpointLoader.load_checkpoint(self.init_cfg.checkpoint, logger=logger, map_location='cpu')
            if 'state_dict' in ckpt:
                _state_dict = ckpt['state_dict']
            elif 'model' in ckpt:
                _state_dict = ckpt['model']
            else:
                _state_dict = ckpt
            # no weight conversion implemented for 3D variant
            state_dict = OrderedDict()
            for k, v in _state_dict.items():
                if k.startswith('backbone.'):
                    state_dict[k[9:]] = v
            if list(state_dict.keys()) and list(state_dict.keys())[0].startswith('module.'):
                state_dict = {k[7:]: v for k, v in state_dict.items()}
            self.load_state_dict(state_dict, False)

    def forward(self, x: torch.Tensor):
        # x: (B, C, D, H, W)
        x, dhw_shape = self.patch_embed(x)
        if self.use_abs_pos_embed:
            x = x + self.absolute_pos_embed
        x = self.drop_after_pos(x)
        outs = []
        for i, stage in enumerate(self.stages):
            x, dhw_shape, out, out_dhw_shape = stage(x, dhw_shape)
            if i in self.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                out = norm_layer(out)
                D, H, W = out_dhw_shape
                out = out.view(-1, D, H, W, self.num_features[i]).permute(0, 4, 1, 2, 3).contiguous()
                outs.append(out)

        return outs


