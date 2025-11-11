import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau


def build_optimizer(args, model, model_type):
    if model_type == 'gps':
        lr = args.lr_gps
        optimizer_name = args.optimizer_gps
    elif model_type == 'image':
        lr = args.lr_img
        optimizer_name = args.optimizer_img
    elif model_type == 'logs':
        lr = args.lr_logs
        optimizer_name = args.optimizer_logs
    elif model_type == 'anomaly':
        lr = args.lr_anomaly
        optimizer_name = args.optimizer
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    # 确保模型参数在 GPU 上
    optimizer = getattr(torch.optim, optimizer_name)(
        model.parameters(),
        lr=lr,
        weight_decay=args.weight_decay,
        amsgrad=args.amsgrad
    )

    return optimizer

def build_lr_scheduler(args, optimizer):
    if args.lr_scheduler == 'ReduceLROnPlateau':
        lr_scheduler = ReduceLROnPlateau(optimizer, args.mode, args.factor, args.patience,
                                                      args.verbose)
    else:
        lr_scheduler = getattr(torch.optim.lr_scheduler, args.lr_scheduler)(optimizer, args.step_size, args.gamma)
    return lr_scheduler
