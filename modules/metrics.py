import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import numpy as np


def calculate_metrics(y_true, y_pred):
    # y_pred = np.argmax(y_pred, axis=1)  # 如果 y_pred 是概率分布，转换为类别标签
    # metrics = {
    #     "accuracy": round(accuracy_score(y_true, np.round(y_pred)), 4),
    #     "precision": round(precision_score(y_true, np.round(y_pred), average='weighted'), 4),
    #     "recall": round(recall_score(y_true, np.round(y_pred), average='weighted'), 4),
    #     "f1": round(f1_score(y_true, np.round(y_pred), average='weighted'), 4)
    # }
    metrics = {
        "accuracy": round(accuracy_score(y_true, np.round(y_pred)), 4),
        "precision": round(precision_score(y_true, np.round(y_pred)), 4),
        "recall": round(recall_score(y_true, np.round(y_pred)), 4),
        "f1": round(f1_score(y_true, np.round(y_pred)), 4)
    }

    return metrics

def metrics_gps(y_true, y_pred):
    return calculate_metrics(y_true, y_pred)

def metrics_img(y_true, y_pred):
    return calculate_metrics(y_true, y_pred)

def metrics_logs(y_true, y_pred):
    # 处理日志分类任务，将概率输出转换为类别标签
    if len(y_pred[0].shape) > 0 and y_pred[0].shape[0] > 1:  # 如果y_pred是多维的（概率分布）
        y_pred_labels = np.array([np.argmax(pred) for pred in y_pred])  
    else:
        y_pred_labels = np.round(y_pred)  # 如果已经是二分类的概率值
    
    y_true_array = np.array(y_true).squeeze()
    
    return {
        "accuracy": round(accuracy_score(y_true_array, y_pred_labels), 4),
        "precision": round(precision_score(y_true_array, y_pred_labels, average='weighted', zero_division=0), 4),
        "recall": round(recall_score(y_true_array, y_pred_labels, average='weighted', zero_division=0), 4),
        "f1": round(f1_score(y_true_array, y_pred_labels, average='weighted', zero_division=0), 4)
    }

def metrics(y_true, y_pred):
    return calculate_metrics(y_true, y_pred)

def compute_mlc(gt, pred, label_set):
    """
    Computes multi-label classification metrics.

    :param gt: Ground truth binary labels (numpy array).
    :param pred: Predicted probabilities (numpy array).
    :param label_set: List of label names corresponding to the columns of gt and pred.
    :return: Dictionary with metric names as keys and computed values as values.
    """
    res_mlc = {}
    avg_aucroc = 0
    for i, label in enumerate(label_set):
        res_mlc['AUCROC_' + label] = roc_auc_score(gt[:, i], pred[:, i])
        avg_aucroc += res_mlc['AUCROC_' + label]
    res_mlc['AVG_AUCROC'] = avg_aucroc / len(label_set)

    res_mlc['F1_MACRO'] = f1_score(gt, pred, average="macro")
    res_mlc['F1_MICRO'] = f1_score(gt, pred, average="micro")
    res_mlc['WEIGHTED_F1'] = f1_score(gt, pred, average="weighted")
    res_mlc['RECALL_MACRO'] = recall_score(gt, pred, average="macro")
    res_mlc['RECALL_MICRO'] = recall_score(gt, pred, average="micro")
    res_mlc['WEIGHTED_RECALL'] = recall_score(gt, pred, average="weighted")
    res_mlc['PRECISION_MACRO'] = precision_score(gt, pred, average="macro")
    res_mlc['PRECISION_MICRO'] = precision_score(gt, pred, average="micro")
    res_mlc['WEIGHTED_PRECISION'] = precision_score(gt, pred, average="weighted")

    return res_mlc



