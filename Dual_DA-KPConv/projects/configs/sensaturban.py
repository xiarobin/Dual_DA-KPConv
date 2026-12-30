# Data
p = dict(
    data_root=None,
    train_areas=None,
    val_areas=None,
    test_areas=None,
    load_dim=None,
    use_dim=None,
    num_points=None,
    block_size=None,
    first_voxel_size=None,
    enlarge_size=None,
    rot_range=None,
    scale_ratio_range=None,
    use_normalized_coord=None,

    # Network
    in_channels_spa=None,
    in_channels_spe=None,
    spa_used=None,
    kernel_size=None,
    k_neighbor=None,
    neck_k_neighbor=None,
    kpconv_channels=None,
    voxel_size=None,
    radius=None,
    sample_method=None,
    query_method=None,
    sample_type=None,
    stack=None,
    input_dims=None,
    share_planes=None,
    fp_channels=None,
    channels=None,
    dropout_ratio=None,
    norm_cfg=None,
    act_cfg=None,
    loss_type=None,
    loss_weight=None,
    class_weight=None,

    # Training
    seed=None,
    batch_size=None,
    num_workers=None,
    optimizer=None,
    lr=None,
    weight_decay=None,
    betas=None,
    optim_wrapper=None,
    scheduler=None,
    max_epochs=None,
    val_interval=None,
    checkpoint_interval=None,
    save_best=None,
    log_interval=None,

    # Evaluation
    eval_batch_size=None,
    eval_workers=None,
    inference_mode=None,
    inference_batch_size=None,
    inference_voxel_size=None,
    sample_rate=None,
    window_expansion=None,
)

dataset_type = 'SensatUrbanSegDataset'
class_names = ('Ground', 'Vegetation', 'Building', 'Wall', 'Bridge', 'Parking', 'Rail', 'Traffic Road', 'Street Furniture', 'Car', 'Footpath', 'Bike', 'Water')
optional = ('class_weight', 'betas')
missing = [key for key, value in p.items() if value is None and key not in optional]
if missing:
    raise ValueError('Fill the template fields: ' + ', '.join(missing))

areas = [p['train_areas'], p['val_areas'], p['test_areas']]
if not all(isinstance(ids, (list, tuple)) and ids for ids in areas):
    raise ValueError('Each split needs a nonempty list of region IDs.')
ids_flat = [area for ids in areas for area in ids]
if any(not isinstance(i, str) or not i.strip() or '/' in i or chr(92) in i or i in ('.', '..') for i in ids_flat):
    raise ValueError('SensatUrban requires scene names without paths.')
if len(set(ids_flat)) != len(ids_flat):
    raise ValueError('Duplicate or overlapping region IDs.')
if not isinstance(p['data_root'], str) or not p['data_root'].strip():
    raise ValueError('Set data_root to the dataset directory.')
for key in ('num_points', 'load_dim', 'batch_size', 'eval_batch_size', 'inference_batch_size',
            'max_epochs', 'val_interval', 'checkpoint_interval', 'log_interval',
            'kernel_size', 'k_neighbor', 'neck_k_neighbor', 'channels'):
    if type(p[key]) is not int or p[key] < 1:
        raise ValueError(key + ' must be a positive integer.')
for key in ('num_workers', 'eval_workers', 'seed'):
    if type(p[key]) is not int or p[key] < 0:
        raise ValueError(key + ' must be a nonnegative integer.')
for key in ('block_size', 'first_voxel_size', 'inference_voxel_size', 'window_expansion', 'lr', 'sample_rate'):
    if not p[key] > 0:
        raise ValueError(key + ' must be positive.')
if len(p['use_dim']) != 6 or list(p['use_dim'][:3]) != [0, 1, 2] or len(set(p['use_dim'])) != 6:
    raise ValueError('use_dim must select XYZ followed by three distinct feature columns.')
if any(type(i) is not int or i < 0 or i >= p['load_dim'] for i in p['use_dim']):
    raise ValueError('use_dim contains an invalid column index.')
if any(type(p[key]) is not bool for key in ('use_normalized_coord', 'spa_used', 'stack')):
    raise ValueError('Use booleans for use_normalized_coord, spa_used and stack.')
if not p['use_normalized_coord'] or p['in_channels_spe'] != 3 or p['in_channels_spa'] != (3 if p['spa_used'] else 2):
    raise ValueError('Check normalized coordinates and the two feature widths.')
if not 0 < p['sample_rate'] <= 1:
    raise ValueError('sample_rate must be a fraction of the window size.')
if p['class_weight'] is not None and len(p['class_weight']) != len(class_names):
    raise ValueError('Supply one weight per class or leave class_weight as None.')
if p['k_neighbor'] > 64 or p['neck_k_neighbor'] > 64:
    raise ValueError('The bundled CUDA query kernel supports at most 64 neighbors.')
if p['query_method'] not in ('knn', 'ball', 'knn+ball', 'ball+knn'):
    raise ValueError('Check query_method.')
if '+' in p['query_method'] and p['k_neighbor'] % 2:
    raise ValueError('Hybrid queries require an even k_neighbor.')
if p['sample_type'] not in ('VoxelSp', 'RandomSp') or p['sample_method'] not in ('grid', 'rand', 'grid+rand'):
    raise ValueError('Check sample_type and sample_method.')
if p['stack'] == ('grid' in p['sample_method']) or (p['stack'] and p['sample_type'] == 'VoxelSp'):
    raise ValueError('Use unstacked batches for grid sampling and stacked fixed-length patches for rand.')
if p['inference_mode'] not in ('slide', 'grid_slide') or (p['stack'] and p['inference_mode'] == 'grid_slide'):
    raise ValueError('Use slide for stacked patches. Unstacked patches also support grid_slide.')
stages = len(p['kpconv_channels'])
if stages < 2 or any(len(p[key]) != stages for key in ('input_dims', 'share_planes', 'radius')):
    raise ValueError('Provide a radius, attention dimension and group size for each encoder stage.')
if len(p['voxel_size']) != stages - 1 or len(p['fp_channels']) != stages - 1:
    raise ValueError('Provide one voxel size and decoder channel sequence per transition.')
for level, widths in enumerate(p['kpconv_channels']):
    index = -1 if level == stages - 1 else -2
    if len(widths) < -index or widths[index] != p['input_dims'][level]:
        raise ValueError('Attention dimensions must match encoder outputs.')
    if p['share_planes'][level] <= 0 or widths[index] % p['share_planes'][level]:
        raise ValueError('Attention dimensions must be divisible by their group sizes.')
decoder_width = 2 * p['input_dims'][-1]
for block, skip_width in zip(p['fp_channels'], reversed(p['input_dims'][:-1])):
    if len(block) < 2 or block[0] != decoder_width + 2 * skip_width:
        raise ValueError('Check decoder input widths against the concatenated features.')
    decoder_width = block[-1]
del block, skip_width, decoder_width
if not isinstance(p['scheduler'], (list, tuple)) or not p['scheduler'] or not all(isinstance(v, dict) and 'type' in v for v in p['scheduler']):
    raise ValueError('Provide the MMEngine scheduler as a nonempty list of dictionaries.')

custom_imports = dict(imports=['projects.mmdet3d_plugin'], allow_failed_imports=False)
default_scope = 'mmdet3d'
randomness = dict(seed=p['seed'])
num_classes = len(class_names)
point_args = dict(coord_type='DEPTH', shift_height=False, use_color=True,
                  load_dim=p['load_dim'], use_dim=p['use_dim'], backend_args=None)
annotation = dict(type='LoadAnnotations3D', with_bbox_3d=False, with_label_3d=False,
                  with_mask_3d=False, with_seg_3d=True, backend_args=None)
train_pipeline = [
    dict(type='LoadPointsFromDict', **point_args),
    annotation.copy(),
    dict(type='PointSegClassMapping'),
    dict(type='PatchPointSample', num_points=p['num_points'], block_size=p['block_size'],
         sample_type=p['sample_type'], sample_voxel_size=p['first_voxel_size'],
         ignore_index=num_classes, use_normalized_coord=p['use_normalized_coord'],
         enlarge_size=p['enlarge_size']),
    dict(type='GlobalRotScaleTrans', rot_range=p['rot_range'], scale_ratio_range=p['scale_ratio_range']),
    dict(type='PointShuffle'),
    dict(type='Pack3DDetInputs', keys=['points', 'pts_semantic_mask']),
]
test_pipeline = [
    dict(type='LoadPointsFromFile', **point_args),
    annotation.copy(),
    dict(type='Pack3DDetInputs', keys=['points']),
]
eval_pipeline = test_pipeline.copy()
tta_pipeline = test_pipeline[:-1] + [
    dict(type='TestTimeAug', transforms=[
        [dict(type='RandomFlip3D', sync_2d=False, flip_ratio_bev_horizontal=0.0, flip_ratio_bev_vertical=0.0)],
        [test_pipeline[-1].copy()],
    ])
]
tta_model = dict(type='Seg3DTTAModel')
loaders = []
for split_index, split_ids in enumerate(areas):
    training = split_index == 0
    scenes = list(split_ids)
    workers = p['num_workers'] if training else p['eval_workers']
    loaders.append(dict(
        batch_size=p['batch_size'] if training else p['eval_batch_size'],
        num_workers=workers,
        persistent_workers=workers > 0,
        drop_last=False,
        sampler=dict(type='DefaultSampler', shuffle=training),
        dataset=dict(
            type=dataset_type,
            data_root=p['data_root'],
            ann_files=[f'sensaturban_infos_{name}.pkl' for name in scenes],
            scene_idxs=[f'seg_info/{name}_resampled_scene_idxs.npy' for name in scenes],
            metainfo=dict(classes=class_names),
            data_prefix=dict(pts='points', pts_semantic_mask='semantic_mask'),
            pipeline=train_pipeline if training else test_pipeline,
            modality=dict(use_lidar=True, use_camera=False),
            ignore_index=num_classes,
            test_mode=not training,
            serialize_data=False,
            backend_args=None,
        ),
    ))
train_dataloader, val_dataloader, test_dataloader = loaders
val_evaluator = dict(type='SegMetric')
test_evaluator = dict(type='SegMetric')
del loaders, scenes, workers, split_index, split_ids, training, areas, ids_flat, optional, missing, key, level, widths, index

model = dict(
    type='EncoderDecoder3D_P',
    data_preprocessor=dict(type='Det3DDataPreprocessor'),
    backbone=dict(
        type='Dual_KPFCNNBackbone',
        in_channels_spa=p['in_channels_spa'], in_channels_spe=p['in_channels_spe'],
        spa_used=p['spa_used'], kernel_size=p['kernel_size'],
        k_neighbor=p['k_neighbor'], neck_k_neighbor=p['neck_k_neighbor'],
        kpconv_channels=p['kpconv_channels'], voxel_size=p['voxel_size'], radius=p['radius'],
        sample_method=p['sample_method'], query_method=p['query_method'],
        norm_cfg=p['norm_cfg'], act_cfg=p['act_cfg'],
    ),
    neck=dict(type='VectorCrossAttentionNeck', input_dims=p['input_dims'], share_planes=p['share_planes']),
    decode_head=dict(
        type='KPFCNNHead', fp_channels=p['fp_channels'], channels=p['channels'],
        stack=p['stack'], num_classes=num_classes, ignore_index=num_classes,
        dropout_ratio=p['dropout_ratio'], conv_cfg=dict(type='Conv1d'),
        norm_cfg=p['norm_cfg'], act_cfg=p['act_cfg'],
        loss_decode=dict(type=p['loss_type'], use_sigmoid=False,
                         class_weight=p['class_weight'], loss_weight=p['loss_weight']),
    ),
    train_cfg=dict(stack=p['stack'], voxel_size=p['first_voxel_size']),
    test_cfg=dict(mode=p['inference_mode'], num_points=p['num_points'], block_size=p['block_size'],
                  batch_size=p['inference_batch_size'], sample_rate=p['sample_rate'],
                  voxel_size=p['inference_voxel_size'], window_expansion=p['window_expansion'],
                  use_normalized_coord=p['use_normalized_coord']),
)
optimizer_settings = dict(type=p['optimizer'], lr=p['lr'], weight_decay=p['weight_decay'])
if p['betas'] is not None:
    optimizer_settings['betas'] = tuple(p['betas'])
optim_wrapper = dict(type=p['optim_wrapper'], optimizer=optimizer_settings)
param_scheduler = p['scheduler']
train_cfg = dict(by_epoch=True, max_epochs=p['max_epochs'], val_interval=p['val_interval'])
val_cfg = dict()
test_cfg = dict()
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=p['log_interval']),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook_P', interval=p['checkpoint_interval'], by_epoch=True,
                    save_best=p['save_best'], rule='greater'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='Det3DVisualizationHook'),
)
visualizer = dict(type='Visualizer', vis_backends=[dict(type='LocalVisBackend')], name='visualizer')
del p, point_args, annotation, optimizer_settings, num_classes, stages
