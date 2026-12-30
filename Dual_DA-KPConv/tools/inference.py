# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser

from mmdet3d.apis import inference_segmentor, init_model
from mmdet3d.registry import VISUALIZERS
from tools.dataset_converters.ply import write_ply


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("pcd", help="Point cloud file")
    parser.add_argument("config", help="Config file")
    parser.add_argument("checkpoint", help="Checkpoint file")
    parser.add_argument("--device", required=True, help="Device used for inference")
    parser.add_argument("--out-dir", type=str, required=True, help="dir to save results")
    parser.add_argument("--show", action="store_true", help="show online visualization results")
    parser.add_argument(
        "--snapshot", action="store_true", help="whether to save online visualization results"
    )
    args = parser.parse_args()
    return args


def main(args):
    model = init_model(args.config, args.checkpoint, device=args.device)

    visualizer = VISUALIZERS.build(model.cfg.visualizer)
    visualizer.dataset_meta = model.dataset_meta

    result, data = inference_segmentor(model, args.pcd)
    points = data["inputs"]["points"]
    data_input = dict(points=points)
    coord = points[:, :3].cpu().numpy().astype("float32")
    pred = result.pred_pts_seg.values()[0].cpu().numpy().reshape(-1, 1).astype("int32")
    write_ply(args.out_dir + ".ply", [coord, pred], ["x", "y", "z", "pred"])


if __name__ == "__main__":
    args = parse_args()
    main(args)
