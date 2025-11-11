import datetime
import os
from abc import abstractmethod
from datetime import datetime
import time
import csv
import numpy as np
import torch
import pandas as pd
from numpy import inf
from sklearn.cluster import KMeans, DBSCAN
from tqdm import tqdm

from modules.metrics import calculate_metrics

class BaseTrainer(object):
    def __init__(self, model, model_type, criterion,
                 metrics_gps, metrics_img, metrics_logs, metrics,
                 optimizer_gps, optimizer_img, optimizer_logs, optimizer,
                 lr_scheduler,
                 train_dataloader, val_dataloader, test_dataloader, args):
        self.args = args

        # Setup GPU
        if args.com_parallel:
            self.device, device_ids = self._prepare_device(args.n_gpu, args.gpu_id)
        else:
            self.device = torch.device('cuda:' + str(args.gpu_id))
            device_ids = [args.gpu_id]

        self.model = model.to(self.device)
        if len(device_ids) > 1:
            self.model = torch.nn.DataParallel(model, device_ids=device_ids)

        self.lr_scheduler = lr_scheduler
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader

        # Optimizers
        self.optimizer_gps = optimizer_gps
        self.optimizer_img = optimizer_img
        self.optimizer_logs = optimizer_logs
        self.optimizer = optimizer

        # Loss & metrics
        self.criterion = criterion
        self.metrics_gps = metrics_gps
        self.metrics_img = metrics_img
        self.metrics_logs = metrics_logs
        self.metrics = metrics
        self.model_type = model_type

        # Trainer parameters
        self.lr_gps = args.lr_gps
        self.lr_img = args.lr_img
        self.lr_logs = args.lr_logs
        self.lr_anomaly = args.lr_anomaly
        self.batch_size = args.batch_size
        self.epochs = args.epochs
        self.save_period = args.save_period

        # Monitoring
        self.mnt_mode = args.monitor_mode
        self.mnt_metric = 'val_' + args.monitor_metric
        self.mnt_metric_test = 'test_' + args.monitor_metric
        assert self.mnt_mode in ['min', 'max']
        self.mnt_best = inf if self.mnt_mode == 'min' else -inf
        self.early_stop = getattr(args, 'early_stop', inf)

        # Checkpoints
        self.start_epoch = 1
        self.checkpoint_dir = args.save_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        if args.resume is not None:
            self._resume_checkpoint(args.resume)

        self.best_recorder = {'val': {self.mnt_metric: self.mnt_best},
                              'test': {self.mnt_metric_test: self.mnt_best}}

    def _print_and_log(self, epoch, log, model_type):
        current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        width = 12  # width for the metric names
        print(f'{model_type.capitalize()} Epoch [{epoch}/{self.epochs}], '
              f'Train Loss: {log.get("train_loss", 0):.4f}')
            #   f'Validation Loss: {log.get("val_loss", 0):.4f}, '
            #   f'Test Loss: {log.get("test_loss", 0):.4f}')
        print('-' * 80)
        # Print validation results
        print(f'{model_type.capitalize()} Validation:')
        print(f'{"Accuracy":<{width}} {"Precision":<{width}} {"Recall":<{width}} {"F1 Score":<{width}}')
        print(
            f'{log.get("val_accuracy", 0):<{width}.4f} {log.get("val_precision", 0):<{width}.4f} {log.get("val_recall", 0):<{width}.4f} {log.get("val_f1", 0):<{width}.4f}')
        print('-' * 80)
        # Print test results
        print(f'{model_type.capitalize()} Test:')
        print(f'{"Accuracy":<{width}} {"Precision":<{width}} {"Recall":<{width}} {"F1 Score":<{width}}')
        print(
            f'{log.get("test_accuracy", 0):<{width}.4f} {log.get("test_precision", 0):<{width}.4f} {log.get("test_recall", 0):<{width}.4f} {log.get("test_f1", 0):<{width}.4f}')
        print('-' * 80)

        # Save metrics to log file
        with open("log.txt", "a") as log_file:
            if epoch == 1:  # Log the initial details
                log_file.write(f'{current_time}\n')
                log_file.write(f'{model_type.capitalize()}:  Batch Size: {self.batch_size}\n')
            log_file.write(f'Epoch: {epoch}/{self.epochs}\n')
            log_file.write(f'{model_type.capitalize()} Metrics:\n')
            log_file.write(f'{"Train Loss":<25} {log.get("train_loss", 0):.4f}\n')
            # log_file.write(f'{"Validation Loss":<25} {log.get("val_loss", 0):.4f}\n')
            # log_file.write(f'{"Test Loss":<25} {log.get("test_loss", 0):.4f}\n')
            log_file.write('-' * 80 + '\n')
            # Validation metrics
            log_file.write('Validation Metrics:\n')
            log_file.write(
                f'{"Accuracy":<{width}} {"Precision":<{width}} {"Recall":<{width}} {"F1 Score":<{width}}\n')
            log_file.write(
                f'{log.get("val_accuracy", 0):<{width}.4f} {log.get("val_precision", 0):<{width}.4f} {log.get("val_recall", 0):<{width}.4f} {log.get("val_f1", 0):<{width}.4f}\n')
            log_file.write('-' * 80 + '\n')
            # Test metrics
            log_file.write('Test Metrics:\n')
            log_file.write(
                f'{"Accuracy":<{width}} {"Precision":<{width}} {"Recall":<{width}} {"F1 Score":<{width}}\n')
            log_file.write(
                f'{log.get("test_accuracy", 0):<{width}.4f} {log.get("test_precision", 0):<{width}.4f} {log.get("test_recall", 0):<{width}.4f} {log.get("test_f1", 0):<{width}.4f}\n')
            log_file.write('\n')

    def _print_and_csv(self, epoch, log, model_type):
        import time
        import csv

        # 获取当前时间戳
        timestamp = time.strftime('%Y%m%d_%H%M%S')

        # 获取 batch_size 和 lr（根据 model_type 决定）
        if model_type == "gps":
            lr = self.lr_gps
        elif model_type == "image":
            lr = self.lr_img
        elif model_type == "logs":
            lr = self.lr_logs
        elif model_type in ["anomaly"]:
            lr = self.lr_anomaly
        else:
            lr = self.args.lr_gps  # 默认值

        batch_size = self.args.batch_size

        # 文件名按时间戳+batch+lr命名
        file_name = f"{timestamp}_batch{batch_size}_lr{lr}.csv"
        csv_file_path = os.path.join("/home/tmy/experiment/MMAD", file_name)

        # 检查文件是否存在
        file_exists = os.path.exists(csv_file_path)

        # 打开 CSV 文件并写入数据
        with open(csv_file_path, mode='a', newline='') as csv_file:
            writer = csv.writer(csv_file)

            # 如果是新文件，写入模型参数信息和表头
            if not file_exists:
                params_info = [
                    f"mode_img={self.args.mode_img}",
                    f"mode_img_gps={self.args.mode_img_gps}",
                    f"lambda_gps={self.args.lambda_gps}",
                    f"lambda_img={self.args.lambda_img}",
                    f"lambda_anomaly={self.args.lambda_anomaly}",
                    f"lambda_logs={self.args.lambda_logs}",
                ]
                writer.writerow(["# Parameter Info:"] + params_info)
                writer.writerow(["Epoch", "Train Loss", "Train Time", "Test Accuracy", "Test Precision", "Test Recall", "Test F1"])

            # 写入本轮训练结果
            writer.writerow([
                epoch,
                f"{log.get('train_loss', 0):.4f}",
                f"{log.get('train_time', 0):.2f}",
                f"{log.get('test_accuracy', 0):.4f}",
                f"{log.get('test_precision', 0):.4f}",
                f"{log.get('test_recall', 0):.4f}",
                f"{log.get('test_f1', 0):.4f}"
            ])

    @abstractmethod
    def _train_epoch(self, epoch, model_type):
        """
        Training logic for an epoch

        :param epoch: Current epoch number
        """
        raise NotImplementedError

    def train(self):
        """
        Full training logic
        """
        not_improved_count = 0
        for epoch in range(self.start_epoch, self.epochs + 1):
            result = self._train_epoch(epoch, model_type=self.model_type)

            # Save logged information into log dict
            log = {'epoch': epoch}
            log.update(result)
            self._record_best(log)

            # Print logged information to the screen
            # for key, value in log.items():
            #     print('\t{:15s}: {}'.format(str(key), value))
            # Print logs
            self._print_and_log(epoch, log, self.model_type)
            # self._print_and_csv(epoch, log, self.model_type)

            # Evaluate model performance according to configured metric, save best checkpoint as model_best
            best = False
            if self.mnt_mode != 'off':
                try:
                    # Check whether model performance improved or not, according to specified metric (mnt_metric)
                    improved = (self.mnt_mode == 'min' and log[self.mnt_metric] <= self.mnt_best) or \
                               (self.mnt_mode == 'max' and log[self.mnt_metric] >= self.mnt_best)
                except KeyError:
                    print(
                        f"Warning: Metric '{self.mnt_metric}' is not found. Model performance monitoring is disabled.")
                    self.mnt_mode = 'off'
                    improved = False

                if improved:
                    self.mnt_best = log[self.mnt_metric]
                    not_improved_count = 0
                    best = True
                else:
                    not_improved_count += 1

                if not_improved_count > self.early_stop:
                    print(f"Validation performance didn\'t improve for {self.early_stop} epochs. Training stops.")
                    break

            if epoch % self.save_period == 0:
                self._save_checkpoint(epoch, save_best=best)
        self._print_best()
        self._print_best_to_file()

    def _print_best_to_file(self):
        crt_time = time.asctime(time.localtime(time.time()))
        self.best_recorder['val']['time'] = crt_time
        self.best_recorder['test']['time'] = crt_time
        self.best_recorder['val']['seed'] = self.args.seed
        self.best_recorder['test']['seed'] = self.args.seed
        self.best_recorder['val']['best_model_from'] = 'val'
        self.best_recorder['test']['best_model_from'] = 'test'

        if not os.path.exists(self.args.record_dir):
            os.makedirs(self.args.record_dir)
        record_path = os.path.join(self.args.record_dir, self.args.dataset_name + '.csv')
        if not os.path.exists(record_path):
            record_table = pd.DataFrame()
        else:
            record_table = pd.read_csv(record_path)
        record_table = pd.concat([record_table, pd.DataFrame([self.best_recorder['val']])], ignore_index=True)
        record_table = pd.concat([record_table, pd.DataFrame([self.best_recorder['test']])], ignore_index=True)
        record_table.to_csv(record_path, index=False)

    def _prepare_device(self, n_gpu_use, gpu_id):
        n_gpu = torch.cuda.device_count()
        if n_gpu_use > 0 and n_gpu == 0:
            print("Warning: There\'s no GPU available on this machine," "training will be performed on CPU.")
            n_gpu_use = 0
        if n_gpu_use > n_gpu:
            print(
                "Warning: The number of GPU\'s configured to use is {}, but only {} are available " "on this machine.".format(
                    n_gpu_use, n_gpu))
            n_gpu_use = n_gpu
        device = torch.device("cuda:"+str(gpu_id) if n_gpu_use > 0 else 'cpu')
        list_ids = list(range(n_gpu_use))
        return device, list_ids

    def _save_checkpoint(self, epoch, save_best=False):
        current_time = datetime.now().strftime('%Y%m%d_%H%M%S')
        state = {
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'monitor_best': self.mnt_best
        }
        # filename = os.path.join(self.checkpoint_dir, 'current_checkpoint.pth')
        filename = os.path.join(self.checkpoint_dir, f'{self.model_type}_{current_time}_batch{self.batch_size}_checkpoint.pth')
        torch.save(state, filename)
        print("Saving checkpoint: {} ...".format(filename))
        if save_best:
            filename_best = f'{self.model_type}_batch{self.batch_size}_model_best.pth'
            best_path = os.path.join(self.checkpoint_dir, filename_best)
            torch.save(state, best_path)
            print("Saving current best: {} ...".format(filename_best))

    def _resume_checkpoint(self, resume_path):
        resume_path = str(resume_path)
        print("Loading checkpoint: {} ...".format(resume_path))
        checkpoint = torch.load(resume_path)
        self.start_epoch = checkpoint['epoch'] + 1
        self.mnt_best = checkpoint['monitor_best']
        self.model.load_state_dict(checkpoint['state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])

        print("Checkpoint loaded. Resume training from epoch {}".format(self.start_epoch))

    def _record_best(self, log):
        improved_val = (self.mnt_mode == 'min' and log[self.mnt_metric] <= self.best_recorder['val'][
            self.mnt_metric]) or \
                       (self.mnt_mode == 'max' and log[self.mnt_metric] >= self.best_recorder['val'][self.mnt_metric])
        if improved_val:
            self.best_recorder['val'].update(log)

        improved_test = (self.mnt_mode == 'min' and log[self.mnt_metric_test] <= self.best_recorder['test'][
            self.mnt_metric_test]) or \
                        (self.mnt_mode == 'max' and log[self.mnt_metric_test] >= self.best_recorder['test'][
                            self.mnt_metric_test])
        if improved_test:
            self.best_recorder['test'].update(log)

    
    def _print_best(self):
        # Record the parameters before printing results
        params_info = 'Mode Parameters:\n'
        params_info += '\tmode_img = {}\n'.format(self.args.mode_img)
        params_info += '\tmode_img_gps = {}\n'.format(self.args.mode_img_gps)
        params_info += '\tlambda_gps = {}\n'.format(self.args.lambda_gps)
        params_info += '\tlambda_img = {}\n'.format(self.args.lambda_img)
        params_info += '\tlambda_logs = {}\n'.format(self.args.lambda_logs)
        params_info += '\tlambda_anomaly = {}\n'.format(self.args.lambda_anomaly)
    
        
        # Prepare the test results
        test_results = 'Best results (w.r.t {}) in test set:\n'.format(self.args.monitor_metric)
        for key, value in self.best_recorder['test'].items():
            test_results += '\t{:15s}: {}\n'.format(str(key), value)

        # Print results to console
        print(params_info)  # Print mode parameters
        print(test_results)

        # Write the results to log.txt
        with open("log_res.txt", "a") as log_file:
            log_file.write('-' * 80 + '\n')
            log_file.write(params_info)  # Write mode parameters
            log_file.write(test_results)  # Write test results
            log_file.write('-' * 80 + '\n')

class Trainer(BaseTrainer):
    def __init__(self, model, model_type, criterion, metrics_gps, metrics_img, metrics_logs, metrics,
                 optimizer_gps, optimizer_img, optimizer_logs, optimizer, lr_scheduler,
                 train_dataloader, val_dataloader, test_dataloader, args):
        super(Trainer, self).__init__(model, model_type, criterion, metrics_gps, metrics_img, metrics_logs, metrics,
                                      optimizer_gps, optimizer_img, optimizer_logs, optimizer, lr_scheduler,
                                      train_dataloader, val_dataloader, test_dataloader, args)

    def _train_epoch(self, epoch, model_type):
        # Training
        start_time_train = time.time()
        self.model.train()
        train_loss = 0.0
        for gps_data, gps_label, img_L, img_R, img_label_L, img_label_R, anomaly_label, log_feature, log_label in tqdm(self.train_dataloader, desc=f"Epoch {epoch} Training"):
            gps_data = gps_data.to(self.device)
            gps_label = gps_label.to(self.device).float().unsqueeze(1)
            img_L = img_L.to(self.device)
            img_R = img_R.to(self.device)
            img_label_L = img_label_L.to(self.device).long()
            img_label_R = img_label_R.to(self.device).long()
            anomaly_label = anomaly_label.to(self.device).float().unsqueeze(1)
            log_feature = log_feature.to(self.device)
            log_label = log_label.to(self.device).long()

            if self.model_type == "gps":
                self.optimizer_gps.zero_grad()
                _, gps_outputs = self.model(gps_inputs=gps_data, model_type="gps")
                gps_loss, _, _, _, _ = self.criterion(
                    model_type="gps", gps_outputs=gps_outputs, gps_labels=gps_label
                )
                gps_loss.backward()
                self.optimizer_gps.step()
                train_loss += gps_loss.item()

            elif self.model_type == "image":
                self.optimizer_img.zero_grad()
                _, img_outputs_R = self.model(img_single_inputs=img_L, img_pair_inputs=img_R, model_type="image")
                image_loss_R, _, _, _, _ = self.criterion(
                    model_type="image", image_outputs=img_outputs_R, image_labels=img_label_R
                )
                image_loss_R.backward()
                self.optimizer_img.step()
                train_loss += image_loss_R.item()

            elif self.model_type == "logs":
                self.optimizer_logs.zero_grad()
                _, logs_out = self.model(log_feature=log_feature, model_type="logs")
                log_loss, _, _, _, _ = self.criterion(
                    model_type="logs", logs_outputs=logs_out, logs_labels=log_label
                )
                log_loss.backward()
                self.optimizer_logs.step()
                train_loss += log_loss.item()

            elif self.model_type == "anomaly":
                gps_outputs, _, image_outputs_R, _, anomaly_outputs, logs_out = self.model(
                    gps_inputs=gps_data, img_single_inputs=img_L, img_pair_inputs=img_R,
                    log_feature=log_feature, model_type="anomaly")
                total_loss, gps_loss, image_loss, anomaly_loss, logs_loss = self.criterion(
                    model_type="anomaly",
                    gps_outputs=gps_outputs, gps_labels=gps_label,
                    image_outputs=image_outputs_R, image_labels=img_label_R,
                    anomaly_outputs=anomaly_outputs, anomaly_labels=anomaly_label,
                    logs_outputs=logs_out, logs_labels=log_label
                )
                self.optimizer.zero_grad()
                total_loss.backward()
                self.optimizer.step()
                train_loss += total_loss.item()

        avg_train_loss = train_loss / len(self.train_dataloader) if train_loss else 0
        avg_train_loss = avg_train_loss.item() if isinstance(avg_train_loss, torch.Tensor) else avg_train_loss
        log = {'train_loss': round(avg_train_loss, 4)}
        end_time_train = time.time()
        log['train_time'] = round(end_time_train - start_time_train, 2)
        print(f'Training Time: {log["train_time"]} seconds')

        # Validation
        self.model.eval()
        start_time_val = time.time()
        with torch.no_grad():
            y_true, y_pred = [], []
            for gps_data, gps_label, img_L, img_R, img_label_L, img_label_R, anomaly_label, log_feature, log_label in tqdm(self.val_dataloader, desc='Validation'):
                gps_data = gps_data.to(self.device)
                gps_label = gps_label.to(self.device).float().unsqueeze(1)
                img_L = img_L.to(self.device)
                img_R = img_R.to(self.device)
                img_label_L = img_label_L.to(self.device).long()
                img_label_R = img_label_R.to(self.device).long()
                anomaly_label = anomaly_label.to(self.device).float().unsqueeze(1)
                log_feature = log_feature.to(self.device)
                log_label = log_label.to(self.device).long()

                if self.model_type == "gps":
                    _, gps_outputs = self.model(gps_inputs=gps_data, model_type="gps")
                    y_true.extend(gps_label.cpu().numpy())
                    y_pred.extend(gps_outputs.cpu().numpy())
                elif self.model_type == "image":
                    _, img_outputs_R = self.model(img_single_inputs=img_L, img_pair_inputs=img_R, model_type="image")
                    y_true.extend(img_label_R.cpu().numpy())
                    y_pred.extend(img_outputs_R.cpu().numpy())
                elif self.model_type == "logs":
                    _, logs_out = self.model(log_feature=log_feature, model_type="logs")
                    y_true.extend(log_label.cpu().numpy())
                    y_pred.extend(logs_out.cpu().numpy())
                elif self.model_type == "anomaly":
                    _, _, _, _, anomaly_outputs, _ = self.model(
                        gps_inputs=gps_data, img_single_inputs=img_L, img_pair_inputs=img_R,
                        log_feature=log_feature, model_type="anomaly")
                    y_true.extend(anomaly_label.cpu().numpy())
                    y_pred.extend(anomaly_outputs.cpu().numpy())

        end_time_val = time.time()
        log['val_time'] = round(end_time_val - start_time_val, 2)
        print(f'Validation Time: {log["val_time"]} seconds')
        metric_fn = self.metrics_logs if self.model_type == "logs" else self.metrics
        metrics_results = metric_fn(y_true, y_pred)
        log.update({'val_' + k: v for k, v in metrics_results.items()})

        # Testing
        self.model.eval()
        start_time_test = time.time()
        y_true, y_pred = [], []
        with torch.no_grad():
            for gps_data, gps_label, img_L, img_R, img_label_L, img_label_R, anomaly_label, log_feature, log_label in tqdm(self.test_dataloader, desc='Testing'):
                gps_data = gps_data.to(self.device)
                gps_label = gps_label.to(self.device).float().unsqueeze(1)
                img_L = img_L.to(self.device)
                img_R = img_R.to(self.device)
                img_label_L = img_label_L.to(self.device).long()
                img_label_R = img_label_R.to(self.device).long()
                anomaly_label = anomaly_label.to(self.device).float().unsqueeze(1)
                log_feature = log_feature.to(self.device)
                log_label = log_label.to(self.device).long()

                if self.model_type == "gps":
                    _, gps_outputs = self.model(gps_inputs=gps_data, model_type="gps")
                    y_true.extend(gps_label.cpu().numpy())
                    y_pred.extend(gps_outputs.cpu().numpy())
                elif self.model_type == "image":
                    _, img_outputs_R = self.model(img_single_inputs=img_L, img_pair_inputs=img_R, model_type="image")
                    y_true.extend(img_label_R.cpu().numpy())
                    y_pred.extend(img_outputs_R.cpu().numpy())
                elif self.model_type == "logs":
                    _, logs_out = self.model(log_feature=log_feature, model_type="logs")
                    y_true.extend(log_label.cpu().numpy())
                    y_pred.extend(logs_out.cpu().numpy())
                elif self.model_type == "anomaly":
                    _, _, _, _, anomaly_outputs, _ = self.model(
                        gps_inputs=gps_data, img_single_inputs=img_L, img_pair_inputs=img_R,
                        log_feature=log_feature, model_type="anomaly")
                    y_true.extend(anomaly_label.cpu().numpy())
                    y_pred.extend(anomaly_outputs.cpu().numpy())

        end_time_test = time.time()
        log['test_time'] = round(end_time_test - start_time_test, 2)
        print(f'Testing Time: {log["test_time"]} seconds')
        metric_fn = self.metrics_logs if self.model_type == "logs" else self.metrics
        metrics_results = metric_fn(y_true, y_pred)
        log.update({'test_' + k: v for k, v in metrics_results.items()})

        return log



def train_model(model,  criterion, metrics_gps, metrics_img, metrics_logs, metrics,
                optimizer_gps, optimizer_img, optimizer_logs, optimizer, lr_scheduler,
                train_dataloader, val_dataloader, test_dataloader, args):
    try:
        print("Start GPS training")
        start_time_gps = time.time()  # Start time tracking
        trainer_gps = Trainer(model, 'gps', criterion, metrics_gps, metrics_img, metrics_logs, metrics,
                              optimizer_gps, optimizer_img, optimizer_logs, optimizer, lr_scheduler,
                              train_dataloader, val_dataloader, test_dataloader, args)
        trainer_gps.train()
        end_time_gps = time.time()  # End time tracking
        print(f"Finish GPS training in {round(end_time_gps - start_time_gps, 2)} seconds")
    except Exception as e:
        print(f"Error during GPS training: {e}")

    try:
        print("Start Image training")
        start_time_img = time.time()  # Start time tracking
        trainer_img = Trainer(model, 'image', criterion, metrics_gps, metrics_img, metrics_logs, metrics,
                              optimizer_gps, optimizer_img, optimizer_logs, optimizer, lr_scheduler,
                              train_dataloader, val_dataloader, test_dataloader, args)
        trainer_img.train()
        end_time_img = time.time()  # End time tracking
        print(f"Finish Image training in {round(end_time_img - start_time_img, 2)} seconds")
    except Exception as e:
        print(f"Error during Image training: {e}")

    try:
        print("Start Logs training")
        start_time_logs = time.time()
        trainer_logs = Trainer(model, 'logs', criterion, metrics_gps, metrics_img, metrics_logs, metrics,
                               optimizer_gps, optimizer_img, optimizer_logs, optimizer, lr_scheduler,
                               train_dataloader, val_dataloader, test_dataloader, args)
        trainer_logs.train()
        end_time_logs = time.time()
        print(f"Finish Logs training in {round(end_time_logs - start_time_logs, 2)} seconds")
    except Exception as e:
        print(f"Error during Logs training: {e}")

    try:
        print("Start Anomaly training")
        start_time_ano = time.time()  # Start time tracking
        trainer_anomaly = Trainer(model, 'anomaly', criterion, metrics_gps, metrics_img, metrics_logs, metrics,
                                  optimizer_gps, optimizer_img, optimizer_logs, optimizer, lr_scheduler,
                                  train_dataloader, val_dataloader, test_dataloader, args)
        trainer_anomaly.train()
        end_time_ano = time.time()  # End time tracking
        print(f"Finish Anomaly training in {round(end_time_ano - start_time_ano, 2)} seconds")
    except Exception as e:
        print(f"Error during Anomaly training: {e}")





