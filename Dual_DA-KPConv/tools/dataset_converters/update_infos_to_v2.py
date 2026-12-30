# Copyright (c) OpenMMLab. All rights reserved.
import pickle


def save_scene_info(root, dataset, scene, classes, num_features):
    name = "SensatUrban" if dataset == "sensaturban" else dataset
    categories = {label: index for index, label in enumerate(classes)}
    metainfo = dict(categories=categories, dataset=name, info_version="1.0")
    filename = f"{scene}.bin"
    lidar = dict(num_pts_feats=num_features, lidar_path=filename)
    info = dict(sample_idx=0, lidar_points=lidar, pts_semantic_mask_path=filename, instances=[])
    with (root / f"{dataset}_infos_{scene}.pkl").open("wb") as stream:
        pickle.dump(dict(metainfo=metainfo, data_list=[info]), stream, protocol=4)
