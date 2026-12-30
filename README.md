[README.md](https://github.com/user-attachments/files/36993372/README.md)
# Dual_DA-KPConv

Dual-branch spatial–spectral segmentation of multispectral LiDAR point clouds.

This source package contains blank experiment templates for Titan and SensatUrban. Supply your own experiment settings, data and checkpoints. The templates do not reproduce a particular training run on their own.

## Environment

Use Linux with a compatible PyTorch and CUDA toolchain, including a C++ compiler and NVCC. The original project used PyTorch 1.10 and CUDA 11.1. Install mutually compatible versions of MMEngine, MMCV, MMDetection, MMDetection3D and `torch-points-kernels`. The training pipeline expects `LoadPointsFromDict` in the MMDetection3D registry.

Run from the repository root in the prepared environment.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation ./my_tools/point-cloud-query
```

## Configuration

Copy `projects/configs/titan.py` or `projects/configs/sensaturban.py` to a local Python file. Fill in the `p` dictionary at the top. Only `class_weight` and `betas` may remain `None`. Set `norm_cfg` and `act_cfg` as MMEngine dictionaries and `scheduler` as a list of scheduler dictionaries. Use a metric to maximize for `save_best`.

- Use disjoint lists for `train_areas`, `val_areas` and `test_areas`. Titan takes integer IDs. SensatUrban takes file stems.
- Set `load_dim` to the stored column count. Select XYZ, then three feature columns, in `use_dim`. The spatial branch uses normalized coordinates.
- Specify stage widths, radii, voxel sizes and attention groups together. The grid pipeline uses `VoxelSp`, `grid`, unstacked batches and `grid_slide`. The hybrid query requires an even neighbor count.
- Set `window_expansion` in coordinate units. Set `sample_rate` as a fraction of the patch width.

```bash
cp projects/configs/titan.py experiment.local.py
# Fill the local copy before checking it.
python -m tools.check_config experiment.local.py
```

## Data and execution

For prepared data, go straight to the file check. For conversion, place labeled binary PLY files in `origin_data/` under the data root. Titan file stems follow `area_<id>`. The dataset converters list the input fields and label order. Titan expects precomputed spectral channels. Use the same point count for conversion and training.

```bash
python -m tools.create_data titan --root-path "$DATA_ROOT" --num-points "$NUM_POINTS"
python -m tools.check_config experiment.local.py --check-data
python -m tools.train experiment.local.py --work-dir "$WORK_DIR"
python -m tools.test experiment.local.py "$CHECKPOINT"
python -m tools.inference "$POINT_FILE" experiment.local.py "$CHECKPOINT" --device "$DEVICE" --out-dir "$OUTPUT_STEM"
```

Use `--scenes` to select file stems. The converter uses all input points unless a SensatUrban `--voxel-size` is supplied. The sampling count uses the scene size divided by `--num-points`, with an optional `--sampling-divisor`. Generated per-scene weight files are separate from the loss weights in the configuration.

For offline scoring, use matching PLY file stems and point order in the label and prediction directories. The command reads only the selected split. Pass an optional filename suffix for downsampled data.

```bash
python -m my_tools.offline_test experiment.local.py --split test --labels "$LABEL_DIR" --predictions "$PRED_DIR"
```

## Acknowledgements

[MMDetection3D](https://github.com/open-mmlab/mmdetection3d), [KPConv-PyTorch](https://github.com/HuguesTHOMAS/KPConv-PyTorch), [Point Transformer](https://github.com/POSTECH-CVLab/point-transformer), [Torch Points 3D](https://github.com/torch-points3d/torch-points3d), and [point-cloud-query](https://github.com/HaoRan-hash/point-cloud-query). The bundled query extension comes from the last project. Original author attributions are retained in the source files.
