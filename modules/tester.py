import logging
import os
from abc import abstractmethod

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc
# from sns import sns

from modules.metrics import calculate_metrics
from tqdm import tqdm


class BaseTester(object):
    def __init__(self, model, model_type, criterion, metrics_gps, metrics_img,
                              metrics, optimizer_gps, optimizer_img, optimizer, lr_scheduler,test_dataloader, args):
        self.args = args

        logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                            datefmt='%m/%d/%Y %H:%M:%S', level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        # setup GPU device if available, move model into configured device
        self.device, device_ids = self._prepare_device(args.n_gpu)
        self.model = model.to(self.device)
        if len(device_ids) > 1:
            self.model = torch.nn.DataParallel(model, device_ids=device_ids)
        self.lr_scheduler = lr_scheduler
        self.test_dataloader = test_dataloader
        self.optimizer_gps = optimizer_gps
        self.optimizer_img = optimizer_img
        self.optimizer = optimizer
        self.criterion = criterion
        self.metrics_gps = metrics_gps
        self.metrics_img = metrics_img
        self.model_type = model_type
        self.lr_gps = self.args.lr_gps
        self.lr_img = self.args.lr_img
        self.lr_anomaly = self.args.lr_anomaly
        self.batch_size = self.args.batch_size

        self.epochs = self.args.epochs
        self.save_dir = self.args.save_dir
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

        # self._load_checkpoint(args.load)

    @abstractmethod
    def test(self):
        raise NotImplementedError

    @abstractmethod
    def plot(self):
        raise NotImplementedError

    def _prepare_device(self, n_gpu_use):
        n_gpu = torch.cuda.device_count()
        if n_gpu_use > 0 and n_gpu == 0:
            self.logger.warning(
                "Warning: There\'s no GPU available on this machine," "training will be performed on CPU.")
            n_gpu_use = 0
        if n_gpu_use > n_gpu:
            self.logger.warning(
                "Warning: The number of GPU\'s configured to use is {}, but only {} are available " "on this machine.".format(
                    n_gpu_use, n_gpu))
            n_gpu_use = n_gpu
        device = torch.device('cuda:0' if n_gpu_use > 0 else 'cpu')
        list_ids = list(range(n_gpu_use))
        return device, list_ids

    def _load_checkpoint(self, load_path):
        load_path = str(load_path)
        self.logger.info("Loading checkpoint: {} ...".format(load_path))
        checkpoint = torch.load(load_path)
        self.model.load_state_dict(checkpoint['state_dict'])


class Tester(BaseTester):
    def __init__(self, model, model_type, criterion, metrics_gps, metrics_img, metrics_anomaly, optimizer_gps,
                 optimizer_img, optimizer, lr_scheduler, 
                 test_dataloader, args):
        super(Tester, self).__init__(model, model_type, criterion, metrics_gps, metrics_img, metrics_anomaly, optimizer_gps,
                 optimizer_img, optimizer, lr_scheduler, 
                 test_dataloader, args)

    def test(self):

        self.logger.info('Start to evaluate in the test set.')
        log = dict()
        test_loss = 0.0
        self.model.eval()
        y_true, y_pred, indices = [], [], []  # 新增一个列表记录索引
        with torch.no_grad():
            for idx, gps_data, gps_label, img_L, img_R, img_label_L, img_label_R, anomaly_label in tqdm(self.test_dataloader, desc='Testing'):
                gps_data = gps_data.to(self.device)
                gps_label = gps_label.to(self.device).float().unsqueeze(1)
                img_L = img_L.to(self.device)
                img_R = img_R.to(self.device)
                img_label_L = img_label_L.to(self.device).long()
                img_label_R = img_label_R.to(self.device).long()
                anomaly_label = anomaly_label.to(self.device).float().unsqueeze(1)
                indices.append(idx)
                if self.model_type == "kmeans":
                    _, gps_outputs = self.model(gps_inputs=gps_data, model_type="kmeans")
                    y_true.extend(gps_label.cpu().numpy())
                    y_pred.extend(gps_outputs.cpu().numpy())
                elif self.model_type == "dbscan":
                    _, gps_outputs = self.model(gps_inputs=gps_data, model_type="dbscan")
                    y_true.extend(gps_label.cpu().numpy())
                    y_pred.extend(gps_outputs.cpu().numpy())

                elif self.model_type == "gps":
                    _, gps_outputs = self.model(gps_inputs=gps_data, model_type="gps")
                    y_true.extend(gps_label.cpu().numpy())
                    y_pred.extend(gps_outputs.cpu().numpy())

                elif self.model_type == "image":
                    _, img_outputs_L = self.model(img_single_inputs=img_L, model_type="image")
                    y_true.extend(img_label_L.cpu().numpy())
                    y_pred.extend(img_outputs_L.cpu().numpy())
                    # print(y_true)
                    # print(y_pred)


                elif self.model_type == "anomaly":
                    _, _, _, _, anomaly_outputs = self.model(
                                            gps_inputs=gps_data, img_single_inputs=img_L, img_pair_inputs=img_R, model_type="anomaly"
                                        )
                    y_true.extend(anomaly_label.cpu().numpy())
                    y_pred.extend(anomaly_outputs.cpu().numpy())

            avg_test_loss = test_loss / len(self.test_dataloader) if test_loss else 0
            avg_test_loss = avg_test_loss.item() if isinstance(avg_test_loss, torch.Tensor) else avg_test_loss
            log.update({'test_loss': round(avg_test_loss, 4)})
            metrics_results = calculate_metrics(y_true, y_pred)
            log.update({'test_' + k: v for k, v in metrics_results.items()})

            print(log)

            # test_res, test_gts = pd.DataFrame(y_pred), pd.DataFrame(y_true)
            # test_res.to_csv(os.path.join(self.save_dir, "pred_anomaly.csv"), index=False)
            # test_gts.to_csv(os.path.join(self.save_dir, "true_anomaly.csv"), index=False)
            # # 保存索引、预测值到 CSV 文件
            test_res = pd.DataFrame({'index': indices, 'prediction': y_pred})
            test_gts = pd.DataFrame({'true_label': y_true})
            test_res.to_csv(os.path.join(self.save_dir, "pred_anomaly.csv"), index=False)
            test_gts.to_csv(os.path.join(self.save_dir, "true_anomaly.csv"), index=False)
            # # 筛选出 y_pred > 0.5 的行
            # # filtered_test_res = test_res[test_res['prediction'] < 0.5]
            # filtered_test_res = test_res[(test_res['prediction'] > 0.009) & (test_res['prediction'] < 0.5)]
            # filtered_test_gts = test_gts.loc[filtered_test_res.index]  # 根据筛选后的索引选择对应的真实标签
            # # 保存到 CSV 文件
            # filtered_test_res.to_csv(os.path.join(self.save_dir, "anomaly_pred_nomal.csv"), index=False)
            # filtered_test_gts.to_csv(os.path.join(self.save_dir, "filtered_true_anomaly.csv"), index=False)


        return log

    # def plot(self):
    #     """
    #     绘制测试结果，包括损失曲线、精度曲线、混淆矩阵、ROC曲线等。
    #     :param logs: 记录测试过程中的日志信息，包括损失和指标。
    #     """
    #     logs = self.test()
    #     # 绘制损失曲线
    #     self.plot_loss(logs)
    #     # 绘制GPS、图像和异常检测的混淆矩阵
    #     self.plot_confusion_matrix(logs)
    #     # 绘制ROC曲线
    #     self.plot_roc_curve(logs)
    # def plot_loss(self, logs):
    #     plt.figure(figsize=(10, 6))
    #     plt.plot(logs['val_loss'], label='Validation Loss')
    #     plt.title('Loss Curve')
    #     plt.xlabel('Epochs')
    #     plt.ylabel('Loss')
    #     plt.legend()
    #     plt.grid(True)
    #     plt.savefig(os.path.join(self.save_dir, 'loss_curve.png'))
    #     plt.show()
    # def plot_confusion_matrix(self, logs):
    #     plt.figure(figsize=(18, 5))
    #     # GPS 模型混淆矩阵
    #     plt.subplot(1, 3, 1)
    #     self._plot_confusion_matrix(logs['y_true_gps'], logs['y_pred_gps'], title='GPS Model Confusion Matrix')
    #     # 图像模型混淆矩阵
    #     plt.subplot(1, 3, 2)
    #     self._plot_confusion_matrix(logs['y_true_img'], logs['y_pred_img'], title='Image Model Confusion Matrix')
    #     # 异常检测模型混淆矩阵
    #     plt.subplot(1, 3, 3)
    #     self._plot_confusion_matrix(logs['y_true_anomaly'], logs['y_pred_anomaly'],
    #                                 title='Anomaly Detection Model Confusion Matrix')
    #     plt.tight_layout()
    #     plt.savefig(os.path.join(self.save_dir, 'confusion_matrices.png'))
    #     plt.show()
    # def _plot_confusion_matrix(self, y_true, y_pred, title):
    #     cm = confusion_matrix(y_true, y_pred)
    #     sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    #     plt.title(title)
    #     plt.xlabel('Predicted Label')
    #     plt.ylabel('True Label')
    # def plot_roc_curve(self, logs):
    #     plt.figure(figsize=(10, 6))
    #     self._plot_single_roc_curve(logs['y_true_gps'], logs['y_pred_gps'], label='GPS Model')
    #     self._plot_single_roc_curve(logs['y_true_img'], logs['y_pred_img'], label='Image Model')
    #     self._plot_single_roc_curve(logs['y_true_anomaly'], logs['y_pred_anomaly'], label='Anomaly Detection Model')
    #     plt.title('ROC Curves')
    #     plt.xlabel('False Positive Rate')
    #     plt.ylabel('True Positive Rate')
    #     plt.legend(loc='lower right')
    #     plt.grid(True)
    #     plt.savefig(os.path.join(self.save_dir, 'roc_curves.png'))
    #     plt.show()
    # def _plot_single_roc_curve(self, y_true, y_pred, label):
    #     fpr, tpr, _ = roc_curve(y_true, y_pred)
    #     roc_auc = auc(fpr, tpr)
    #     plt.plot(fpr, tpr, label=f'{label} (AUC = {roc_auc:.2f})')