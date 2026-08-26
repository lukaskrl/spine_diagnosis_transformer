# Copyright (c) OpenMMLab. All rights reserved.
"""Load local checkpoints with ``weights_only=False``.

PyTorch 2.6 flipped the default of ``torch.load`` to ``weights_only=True``,
which refuses any checkpoint carrying non-tensor objects. Checkpoints written by
this project do carry them -- the ``meta`` field holds the training config
(``ConfigDict``) and dataset metainfo -- so they fail to load under the new
default.

This was previously a local patch to ``mmengine.runner.checkpoint``. Instead of
modifying MMEngine, we re-register the local-file scheme through
:meth:`CheckpointLoader.register_scheme`, MMEngine's public extension point, so
this project runs against an unmodified pip-installed MMEngine.

Only the local-file scheme is overridden. Remote schemes (``http://``,
``torchvision://``, ``open-mmlab://``) keep MMEngine's own loaders: those fetch
plain tensor state dicts, for which the safe default is correct and worth
keeping.
"""
import os.path as osp

import torch
from mmengine.runner.checkpoint import CheckpointLoader


def load_from_local(filename, map_location):
    """Load a checkpoint from a local path, allowing non-tensor payloads.

    Mirrors ``mmengine.runner.checkpoint.load_from_local`` but pins
    ``weights_only=False``. The name is kept so MMEngine's "Loads checkpoint by
    local backend" log message still reads correctly.

    Args:
        filename (str): Local checkpoint file path.
        map_location (str, optional): Same as :func:`torch.load`.

    Returns:
        dict or OrderedDict: The loaded checkpoint.
    """
    filename = osp.expanduser(filename)
    if not osp.isfile(filename):
        raise FileNotFoundError(f'{filename} can not be found.')
    return torch.load(filename, map_location=map_location, weights_only=False)


def register_checkpoint_compat() -> None:
    """Override MMEngine's local checkpoint loader. Idempotent."""
    CheckpointLoader.register_scheme('', load_from_local, force=True)
