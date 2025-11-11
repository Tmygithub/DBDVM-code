import torch
import torch.nn as nn

class UnifiedCriterion(nn.Module):
    def __init__(self, weights_image, weights_logs=None,
                 lambda_gps=1.0, lambda_img=1.0, lambda_anomaly=1.0, lambda_logs=1.0):
        super(UnifiedCriterion, self).__init__()
        self.bce_loss = nn.BCELoss()
        self.cross_entropy_loss = nn.CrossEntropyLoss(weight=weights_image)
        self.cross_entropy_logs = nn.CrossEntropyLoss(weight=weights_logs) if weights_logs is not None else nn.CrossEntropyLoss()
        self.lambda_gps = lambda_gps
        self.lambda_img = lambda_img
        self.lambda_anomaly = lambda_anomaly
        self.lambda_logs = lambda_logs

    def forward(self, model_type,
                gps_outputs=None, gps_labels=None,
                image_outputs=None, image_labels=None,
                anomaly_outputs=None, anomaly_labels=None,
                logs_outputs=None, logs_labels=None):
        
        if model_type == "gps":
            gps_loss = self.bce_loss(gps_outputs, gps_labels)
            return gps_loss, 0, 0, 0, 0

        elif model_type == "image":
            image_loss = self.cross_entropy_loss(image_outputs, image_labels)
            return image_loss, 0, 0, 0, 0

        elif model_type == "logs":
            logs_loss = self.cross_entropy_logs(logs_outputs, logs_labels)
            return logs_loss, 0, 0, 0, 0

        elif model_type == "anomaly":
            gps_loss = self.bce_loss(gps_outputs, gps_labels)
            image_loss = self.cross_entropy_loss(image_outputs, image_labels)
            anomaly_loss = self.bce_loss(anomaly_outputs, anomaly_labels)
            logs_loss = self.cross_entropy_logs(logs_outputs, logs_labels)

            total_loss = (
                self.lambda_gps * gps_loss +
                self.lambda_img * image_loss +
                self.lambda_anomaly * anomaly_loss +
                self.lambda_logs * logs_loss
            )
            return total_loss, gps_loss, image_loss, anomaly_loss, logs_loss

        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

def get_criterion(args):
    device = torch.device("cuda:" + str(args.gpu_id) if torch.cuda.is_available() else 'cpu')

    weights_image = torch.tensor([1.0 / 5524, 1.0 / 897, 1.0 / 706], dtype=torch.float32).to(device)

    # 日志类别有 4 类，设置对应的权重
    weights_logs = torch.tensor([1.0 / 2724, 1.0 / 708, 1.0 / 234, 1.0 / 89], dtype=torch.float32).to(device)

    return UnifiedCriterion(
        weights_image=weights_image,
        weights_logs=weights_logs,
        lambda_gps=args.lambda_gps,
        lambda_img=args.lambda_img,
        lambda_anomaly=args.lambda_anomaly,
        lambda_logs=args.lambda_logs  # 可调节新加日志损失的权重
    )
