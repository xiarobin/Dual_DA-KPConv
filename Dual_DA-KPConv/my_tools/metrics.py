#      Hugues THOMAS - 11/06/2018


import numpy as np


def fast_confusion(class_num, true, pred, label_values=None):

    true = np.squeeze(true)
    pred = np.squeeze(pred)
    if len(true.shape) != 1:
        print(true)
        print(pred)
        raise ValueError('Truth values are stored in a {:d}D array instead of 1D array'. format(len(true.shape)))
    if len(pred.shape) != 1:
        raise ValueError('Prediction values are stored in a {:d}D array instead of 1D array'. format(len(pred.shape)))
    if true.dtype not in [np.int32, np.int64]:
        raise ValueError('Truth values are {:s} instead of int32 or int64'.format(true.dtype))
    if pred.dtype not in [np.int32, np.int64]:
        raise ValueError('Prediction values are {:s} instead of int32 or int64'.format(pred.dtype))
    true = true.astype(np.int32)
    pred = pred.astype(np.int32)

    label_values=np.array(range(class_num))

    num_classes = class_num

    if label_values[0] == 0 and label_values[-1] == num_classes - 1:

        vec_conf = np.bincount(true * num_classes + pred)

        if vec_conf.shape[0] < num_classes ** 2:
            vec_conf = np.pad(vec_conf, (0, num_classes ** 2 - vec_conf.shape[0]), 'constant')

        return vec_conf.reshape((num_classes, num_classes))

    else:

        if label_values[0] < 0:
            raise ValueError('Unsupported negative classes')

        label_map = np.zeros((label_values[-1] + 1,), dtype=np.int32)
        for k, v in enumerate(label_values):
            label_map[v] = k

        pred = label_map[pred]
        true = label_map[true]

        vec_conf = np.bincount(true * num_classes + pred)

        if vec_conf.shape[0] < num_classes ** 2:
            vec_conf = np.pad(vec_conf, (0, num_classes ** 2 - vec_conf.shape[0]), 'constant')

        return vec_conf.reshape((num_classes, num_classes))

def fast_metrics(confusions, ignore_unclassified=False):

    if (ignore_unclassified):
        confusions[..., 0, :] = 0
        confusions[..., :, 0] = 0

    TP = np.diagonal(confusions, axis1=-2, axis2=-1)
    TP_plus_FP = np.sum(confusions, axis=-1)
    TP_plus_FN = np.sum(confusions, axis=-2)

    ACC = np.sum(TP, axis=-1) / (np.sum(confusions, axis=(-2, -1)) + 1e-6)

    mask = TP_plus_FP < 1e-6
    REC = TP / (TP_plus_FP + 1e-6)
    PRE = TP / (TP_plus_FN + 1e-6)
    ACC_avg = np.mean(REC[~mask])
    mACC = np.mean(PRE[~mask])

    po=ACC
    pe=np.sum(TP_plus_FN*TP_plus_FP)/(np.sum(confusions, axis=(-2, -1))**2+ 1e-6)
    Kappa=(po-pe)/(1-pe+1e-6)

    IoU = TP / (TP_plus_FP + TP_plus_FN - TP + 1e-6)

    mask = TP_plus_FP < 1e-3
    counts = np.sum(1 - mask, axis=-1)
    mIoU = np.sum(IoU, axis=-1) / (counts + 1e-6)

    return ACC, ACC_avg, Kappa, mIoU, IoU, mACC


def smooth_metrics(confusions, smooth_n=0, ignore_unclassified=False):

    if ignore_unclassified:
        confusions[..., 0, :] = 0
        confusions[..., :, 0] = 0

    smoothed_confusions = confusions.copy()
    if confusions.ndim > 2 and smooth_n > 0:
        for epoch in range(confusions.shape[-3]):
            i0 = max(epoch - smooth_n, 0)
            i1 = min(epoch + smooth_n + 1, confusions.shape[-3])
            smoothed_confusions[..., epoch, :, :] = np.sum(confusions[..., i0:i1, :, :], axis=-3)

    TP = np.diagonal(smoothed_confusions, axis1=-2, axis2=-1)
    TP_plus_FP = np.sum(smoothed_confusions, axis=-2)
    TP_plus_FN = np.sum(smoothed_confusions, axis=-1)

    PRE = TP / (TP_plus_FN + 1e-6)
    REC = TP / (TP_plus_FP + 1e-6)

    ACC = np.sum(TP, axis=-1) / (np.sum(smoothed_confusions, axis=(-2, -1)) + 1e-6)

    F1 = 2 * TP / (TP_plus_FP + TP_plus_FN + 1e-6)

    IoU = F1 / (2 - F1)

    return PRE, REC, F1, IoU, ACC
