import argparse
from pathlib import Path
from runpy import run_path


def main():
    parser = argparse.ArgumentParser(description="Check a filled Dual_DA-KPConv Python configuration.")
    parser.add_argument("config", type=Path)
    parser.add_argument("--check-data", action="store_true", help="Check prepared scene files.")
    args = parser.parse_args()
    try:
        config = run_path(str(args.config))
    except (ValueError, TypeError, KeyError, IndexError, SyntaxError, OSError) as exc:
        parser.error(str(exc))
    missing = []
    for split in ("train", "val", "test"):
        dataset = config[split + "_dataloader"]["dataset"]
        root = Path(dataset["data_root"])
        print(f"{split}: {len(dataset['ann_files'])} scenes")
        if args.check_data:
            for ann, index in zip(dataset["ann_files"], dataset["scene_idxs"]):
                scene = ann.split("_infos_", 1)[1][:-4]
                for part in (ann, index, "points/" + scene + ".bin", "semantic_mask/" + scene + ".bin"):
                    if not (root / part).is_file():
                        missing.append(str(root / part))
    if missing:
        parser.error(f"{len(missing)} file(s) missing. First missing file: {missing[0]}")
    print("Configuration checks passed.")


if __name__ == "__main__":
    main()
