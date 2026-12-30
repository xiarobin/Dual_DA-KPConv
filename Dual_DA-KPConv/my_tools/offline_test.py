import argparse
from pathlib import Path
from runpy import run_path

import numpy as np
from my_tools.metrics import fast_confusion, fast_metrics
from tools.dataset_converters.ply import read_ply


def main():
    parser = argparse.ArgumentParser(description="Evaluate point predictions for one configured subset.")
    parser.add_argument("config", type=Path)
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    if "/" in args.suffix or "\\" in args.suffix:
        parser.error("Expected a filename suffix.")
    cfg = run_path(str(args.config))
    names = cfg["class_names"]
    cm = np.zeros((len(names), len(names)), dtype=np.int64)
    subset = cfg[args.split + "_dataloader"]["dataset"]
    for ann in subset["ann_files"]:
        scene = ann.split("_infos_", 1)[1][:-4] + args.suffix + ".ply"
        truth = read_ply(args.labels / scene)
        output = read_ply(args.predictions / scene)
        if len(truth) != len(output) or any(
            not np.allclose(truth[axis], output[axis], rtol=0, atol=1e-5) for axis in ("x", "y", "z")
        ):
            parser.error(f"{scene}: point coordinates or ordering differ.")
        y = truth["class"].astype(np.int64)
        pred = output["pred"].astype(np.int64)
        if min(y.min(), pred.min()) < 0 or max(y.max(), pred.max()) >= len(names):
            parser.error(f"{scene}: unexpected label ID.")
        cm += fast_confusion(len(names), y, pred)
    oa, avg_acc, kappa, miou, iou, _ = fast_metrics(cm)
    print(f"{args.split}  OA {oa:.6f}  mAcc {avg_acc:.6f}  kappa {kappa:.6f}  mIoU {miou:.6f}")
    for name, score in zip(names, iou):
        print(f"{name}  {score:.6f}")


if __name__ == "__main__":
    main()
