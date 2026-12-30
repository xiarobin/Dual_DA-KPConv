# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import math
from pathlib import Path

from .dataset_converters.outdoor_converter import create_outdoor_info_file


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description="Prepare labeled binary PLY scenes from ROOT/origin_data.")
    parser.add_argument("dataset", choices=("titan", "sensaturban"))
    parser.add_argument("--root-path", type=Path, required=True)
    parser.add_argument("--num-points", type=positive_int, required=True)
    parser.add_argument("--scenes", nargs="+", help="Scene names without .ply. Omit to process all scenes.")
    parser.add_argument("--sampling-divisor", type=positive_int, help="Reduce the number of training samples per scene.")
    parser.add_argument("--voxel-size", type=float, help="Optional SensatUrban voxel size in coordinate units.")
    args = parser.parse_args()
    if args.voxel_size is not None:
        if args.dataset != "sensaturban" or not math.isfinite(args.voxel_size) or args.voxel_size <= 0:
            parser.error("--voxel-size requires sensaturban and a finite positive value")
    try:
        create_outdoor_info_file(args.root_path, args.dataset, args.num_points, args.scenes,
                                 args.sampling_divisor, args.voxel_size)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
