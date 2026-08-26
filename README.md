# Spine Diagnosis Transformer

Out-of-field lumbar bone mineral density (BMD) estimation from thoracic CT, using
3D transformers. Routine thoracic CT often stops at or above T12, so it never
captures L2–L4 — the region DXA uses to diagnose osteoporosis. Predicting lumbar
BMD from such a scan means bridging an anatomy gap (thoracic → lumbar) and a
modality gap (3D CT → 2D DXA).

![Out-of-field lumbar BMD inference from thoracic CT](figures/problem-statement.png)

The model predicts two things per scan: BMD in g/cm² (regression) and the bone
health class — normal / osteopenia / osteoporosis (classification), following the
WHO T-score criteria.

## Framework

![Three-stage thoracic-to-lumbar BMD estimation framework](figures/architecture.png)

1. **Vertebral localization** — a frozen 3D deformable DETR detects C1–L5 in the
   input volume, giving each vertebra a 3D box and an anatomical label.
2. **Dual-path feature fusion** — a *global* path encodes the whole 192³ volume,
   a *local* path encodes each 64³ vertebra volume-of-interest. 3D deformable
   cross-attention lets every vertebra token query the global feature map at its
   own centroid; a class token plus self-attention aggregator collapses the
   result into one descriptor.
3. **Multi-task prediction** — two MLP branches map that descriptor to BMD and
   bone health class.

## Installation

```bash
python -m venv env && source env/bin/activate
pip install -r requirements/build.txt
pip install torch torchvision                  # match your CUDA version
pip install -r requirements/mminstall.txt      # mmcv + mmengine
pip install -r requirements/runtime.txt
pip install -e .
```

`mmcv` and `mmengine` are installed unmodified from PyPI. `mmdet/` in this
repository is a pruned, 3D-extended fork of MMDetection 3.3.0.

## Running

Set `data_root` in `configs/_base_/datasets/` first — the dataset configs point at
absolute paths.

```bash
# full three-stage model
python tools/train.py configs/dual_path_bmd/dualpath_swin_bmd_artillery.py

# single-path baselines
python tools/train.py configs/detr3d/detr3d_r50_regression_artillery.py
python tools/train.py configs/deformable_detr3d/deformable-detr_r50_multitask_artillery.py

# stage 1 on its own (vertebra detection)
python tools/train.py configs/deformable_detr3d/deformable-detr_r50_verse2020.py

# multi-GPU
./tools/dist_train.sh <config> 4

# evaluate
python tools/test.py <config> <checkpoint>
```

The three-stage model needs stage-1 weights: train the VerSe config above, then
point `load_from` at that checkpoint. Setting `vertebra_source='gt'` instead reads
boxes from the annotations, which isolates stage 2 from detector error.

| Config | Task |
| --- | --- |
| `dual_path_bmd/dualpath_swin_bmd_artillery.py` | BMD + class, all three stages |
| `detr3d/detr3d_r50_{regression,classification}_artillery.py` | BMD or class, single-path |
| `deformable_detr3d/deformable-detr_r50_{regression,classification,multitask}_artillery.py` | single-path, deformable |
| `deformable_detr3d/deformable-detr_swin_{classification,multitask}_artillery.py` | single-path, Swin backbone |
| `{detr3d,deformable_detr3d}/*_verse2020.py` | vertebra detection |

Analysis scripts are in `tools/analysis_tools/` — `model_pass_regression.py` and
`validate_regression_model.py` for per-sample predictions and regression plots,
`analyze_logs.py` for training curves.

Tests:

```bash
pip install -r requirements/tests.txt
pytest tests/
```

## Notes

Two deviations from the manuscript:

- Volumes-of-interest are cropped from the **input** volume rather than the
  original full-resolution scan, since the pipeline hands the model one resampled
  volume. The dual-resolution structure is kept; the original HU sampling density
  is not.
- Loss balancing uses **fixed weights**, not GradNorm.

## License

Apache License 2.0. Derived from
[MMDetection](https://github.com/open-mmlab/mmdetection) and
[MMEngine](https://github.com/open-mmlab/mmengine) (OpenMMLab), same license.
