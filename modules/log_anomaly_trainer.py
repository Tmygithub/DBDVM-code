import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Dict, Tuple, Optional
import pickle
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

from modules.log_anomaly_detector import LogAnomalyDetector, LogAnomalyConfig

class LogAnomalyDataset(Dataset):
    """
    日志异常检测数据集
    支持弱监督和自监督学习
    """
    def __init__(self, data: List[Dict], config, mode='train'):
        self.data = data
        self.config = config
        self.mode = mode
        
        # 预处理数据
        self._preprocess_data()
        
    def _preprocess_data(self):
        """预处理数据，提取模板和参数"""
        self.processed_data = []
        
        for item in self.data:
            # 提取模板和参数
            templates = item.get('templates', [])
            params = item.get('params', [])
            gps_states = item.get('gps_states', [])
            image_states = item.get('image_states', [])
            
            # 确保长度一致
            min_length = min(len(templates), len(params))
            if min_length == 0:
                continue
                
            processed_item = {
                'templates': templates[:min_length],
                'params': params[:min_length],
                'gps_states': gps_states[:min_length] if gps_states else None,
                'image_states': image_states[:min_length] if image_states else None,
                'window_id': item.get('window_id', 0),
                'timestamp': item.get('timestamp', 0)
            }
            
            # 添加标签（弱监督）
            if 'label' in item:
                processed_item['label'] = item['label']
            
            self.processed_data.append(processed_item)
    
    def __len__(self):
        return len(self.processed_data)
    
    def __getitem__(self, idx):
        return self.processed_data[idx]
    
    def collate_fn(self, batch):
        """自定义批处理函数"""
        return batch


class LogAnomalyTrainer:
    """
    日志异常检测训练器
    支持弱监督和自监督学习
    """
    def __init__(self, config: LogAnomalyConfig):
        self.config = config
        self.device = config.device
        
        # 初始化模型
        self.model = LogAnomalyDetector(config).to(self.device)
        
        # 优化器
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=1e-5
        )
        
        # 学习率调度器
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )
        
        # 损失函数
        self.bce_loss = nn.BCELoss()
        self.focal_loss = FocalLoss(alpha=0.25, gamma=2.0)
        
        # 训练历史
        self.train_history = {
            'loss': [],
            'accuracy': [],
            'precision': [],
            'recall': [],
            'f1': []
        }
        
    def train_unsupervised_phase(self, dataloader: DataLoader, epochs: int = 50):
        """
        自监督预训练阶段
        使用MLM和Next-Event Prediction任务
        """
        print("开始自监督预训练阶段...")
        
        self.model.train()
        
        for epoch in range(epochs):
            total_loss = 0.0
            mlm_loss_total = 0.0
            nep_loss_total = 0.0
            
            progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
            
            for batch in progress_bar:
                self.optimizer.zero_grad()
                
                batch_loss = 0.0
                batch_size = 0
                
                for item in batch:
                    # MLM损失
                    mlm_loss = self._compute_mlm_loss(item)
                    
                    # Next-Event Prediction损失
                    nep_loss = self._compute_nep_loss(item)
                    
                    # 总损失
                    item_loss = (self.config.lambda_mlm * mlm_loss + 
                               self.config.lambda_hmm * nep_loss)
                    
                    batch_loss += item_loss
                    batch_size += 1
                
                if batch_size > 0:
                    avg_loss = batch_loss / batch_size
                    avg_loss.backward()
                    
                    # 梯度裁剪
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    
                    self.optimizer.step()
                    
                    total_loss += avg_loss.item()
                    mlm_loss_total += mlm_loss.item()
                    nep_loss_total += nep_loss.item()
                
                progress_bar.set_postfix({
                    'Loss': f'{avg_loss.item():.4f}',
                    'MLM': f'{mlm_loss.item():.4f}',
                    'NEP': f'{nep_loss.item():.4f}'
                })
            
            avg_epoch_loss = total_loss / len(dataloader)
            self.scheduler.step(avg_epoch_loss)
            
            print(f"Epoch {epoch+1}: Loss={avg_epoch_loss:.4f}, "
                  f"MLM={mlm_loss_total/len(dataloader):.4f}, "
                  f"NEP={nep_loss_total/len(dataloader):.4f}")
    
    def _compute_mlm_loss(self, item: Dict) -> torch.Tensor:
        """计算Masked Language Model损失"""
        templates = item['templates']
        if len(templates) < 2:
            return torch.tensor(0.0, device=self.device, requires_grad=True)
        
        # 随机遮盖15%的模板
        masked_indices = np.random.choice(
            len(templates), 
            size=max(1, int(0.15 * len(templates))), 
            replace=False
        )
        
        # 创建输入和目标
        input_templates = templates.copy()
        target_templates = templates.copy()
        
        for idx in masked_indices:
            input_templates[idx] = "[MASK]"
        
        # 计算重建损失
        try:
            # 使用序列检测器的Transformer进行预测
            input_ids = [self.model.sequence_detector.get_template_id(t) for t in input_templates]
            target_ids = [self.model.sequence_detector.get_template_id(t) for t in target_templates]
            
            if len(input_ids) == 0:
                return torch.tensor(0.0, device=self.device, requires_grad=True)
            
            input_tensor = torch.tensor(input_ids, dtype=torch.long, device=self.device).unsqueeze(0)
            target_tensor = torch.tensor(target_ids, dtype=torch.long, device=self.device)
            
            # 获取嵌入
            embeddings = self.model.sequence_detector.template_embedding(input_tensor)
            
            # Transformer编码
            encoded = self.model.sequence_detector.transformer(embeddings)
            
            # 预测被遮盖的位置
            masked_outputs = encoded[0, masked_indices, :]
            
            # 计算损失（简化版本）
            mlm_loss = F.cross_entropy(
                masked_outputs, 
                target_tensor[masked_indices],
                reduction='mean'
            )
            
            return mlm_loss
            
        except Exception as e:
            print(f"MLM loss computation error: {e}")
            return torch.tensor(0.0, device=self.device, requires_grad=True)
    
    def _compute_nep_loss(self, item: Dict) -> torch.Tensor:
        """计算Next-Event Prediction损失"""
        templates = item['templates']
        if len(templates) < 2:
            return torch.tensor(0.0, device=self.device, requires_grad=True)
        
        try:
            # 使用HMM转移概率计算NEP损失
            total_log_prob = 0.0
            valid_transitions = 0
            
            for i in range(len(templates) - 1):
                current_template = templates[i]
                next_template = templates[i + 1]
                
                if current_template in self.model.sequence_detector.transition_matrix:
                    transitions = self.model.sequence_detector.transition_matrix[current_template]
                    total_count = self.model.sequence_detector.template_counts[current_template]
                    
                    if next_template in transitions:
                        prob = transitions[next_template] / total_count
                    else:
                        prob = 1e-6  # 平滑处理
                    
                    total_log_prob += np.log(prob)
                    valid_transitions += 1
            
            if valid_transitions == 0:
                return torch.tensor(0.0, device=self.device, requires_grad=True)
            
            # 负对数似然作为损失
            nep_loss = -total_log_prob / valid_transitions
            return torch.tensor(nep_loss, device=self.device, requires_grad=True)
            
        except Exception as e:
            print(f"NEP loss computation error: {e}")
            return torch.tensor(0.0, device=self.device, requires_grad=True)
    
    def train_supervised_phase(self, train_dataloader: DataLoader, 
                             val_dataloader: DataLoader, epochs: int = 50):
        """
        弱监督微调阶段
        """
        print("开始弱监督微调阶段...")
        
        best_f1 = 0.0
        patience_counter = 0
        patience = 15
        
        for epoch in range(epochs):
            # 训练阶段
            train_metrics = self._train_epoch(train_dataloader)
            
            # 验证阶段
            val_metrics = self._evaluate(val_dataloader)
            
            # 更新学习率
            self.scheduler.step(val_metrics['loss'])
            
            # 记录历史
            for key in train_metrics:
                self.train_history[key].append(train_metrics[key])
            
            # 打印结果
            print(f"Epoch {epoch+1}/{epochs}:")
            print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
                  f"Acc: {train_metrics['accuracy']:.4f}, "
                  f"F1: {train_metrics['f1']:.4f}")
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
                  f"Acc: {val_metrics['accuracy']:.4f}, "
                  f"F1: {val_metrics['f1']:.4f}")
            
            # 早停检查
            if val_metrics['f1'] > best_f1:
                best_f1 = val_metrics['f1']
                patience_counter = 0
                # 保存最佳模型
                self._save_model(f"best_log_anomaly_model.pth")
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    def _train_epoch(self, dataloader: DataLoader) -> Dict:
        """训练一个epoch"""
        self.model.train()
        
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        
        progress_bar = tqdm(dataloader, desc="Training")
        
        for batch in progress_bar:
            self.optimizer.zero_grad()
            
            batch_loss = 0.0
            batch_predictions = []
            batch_labels = []
            
            for item in batch:
                # 准备数据
                window_data = {
                    'templates': item['templates'],
                    'params': item['params'],
                    'gps_states': item.get('gps_states'),
                    'image_states': item.get('image_states')
                }
                
                # 前向传播
                anomaly_score, explanation = self.model(window_data)
                
                # 获取标签
                if 'label' in item:
                    label = torch.tensor([item['label']], dtype=torch.float32, device=self.device)
                    
                    # 计算损失
                    loss = self.focal_loss(anomaly_score, label)
                    
                    batch_loss += loss.item()
                    batch_predictions.append(anomaly_score.item())
                    batch_labels.append(item['label'])
            
            if batch_loss > 0:
                avg_loss = batch_loss / len(batch)
                avg_loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                self.optimizer.step()
                
                total_loss += avg_loss
                all_predictions.extend(batch_predictions)
                all_labels.extend(batch_labels)
            
            progress_bar.set_postfix({'Loss': f'{avg_loss:.4f}'})
        
        # 计算指标
        metrics = self._compute_metrics(all_labels, all_predictions)
        metrics['loss'] = total_loss / len(dataloader)
        
        return metrics
    
    def _evaluate(self, dataloader: DataLoader) -> Dict:
        """评估模型"""
        self.model.eval()
        
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in dataloader:
                batch_loss = 0.0
                batch_predictions = []
                batch_labels = []
                
                for item in batch:
                    # 准备数据
                    window_data = {
                        'templates': item['templates'],
                        'params': item['params'],
                        'gps_states': item.get('gps_states'),
                        'image_states': item.get('image_states')
                    }
                    
                    # 前向传播
                    anomaly_score, explanation = self.model(window_data)
                    
                    # 获取标签
                    if 'label' in item:
                        label = torch.tensor([item['label']], dtype=torch.float32, device=self.device)
                        
                        # 计算损失
                        loss = self.focal_loss(anomaly_score, label)
                        batch_loss += loss.item()
                        
                        batch_predictions.append(anomaly_score.item())
                        batch_labels.append(item['label'])
                
                if batch_loss > 0:
                    avg_loss = batch_loss / len(batch)
                    total_loss += avg_loss
                    all_predictions.extend(batch_predictions)
                    all_labels.extend(batch_labels)
        
        # 计算指标
        metrics = self._compute_metrics(all_labels, all_predictions)
        metrics['loss'] = total_loss / len(dataloader)
        
        return metrics
    
    def _compute_metrics(self, labels: List, predictions: List) -> Dict:
        """计算评估指标"""
        if len(labels) == 0 or len(predictions) == 0:
            return {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
        
        # 转换为numpy数组
        labels = np.array(labels)
        predictions = np.array(predictions)
        
        # 二分类预测
        pred_binary = (predictions > 0.5).astype(int)
        
        # 计算指标
        accuracy = np.mean(pred_binary == labels)
        
        # 处理除零情况
        tp = np.sum((pred_binary == 1) & (labels == 1))
        fp = np.sum((pred_binary == 1) & (labels == 0))
        fn = np.sum((pred_binary == 0) & (labels == 1))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    def _save_model(self, filename: str):
        """保存模型"""
        save_path = os.path.join(self.config.save_dir, filename)
        os.makedirs(self.config.save_dir, exist_ok=True)
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'train_history': self.train_history
        }, save_path)
        
        print(f"Model saved to {save_path}")
    
    def load_model(self, filename: str):
        """加载模型"""
        save_path = os.path.join(self.config.save_dir, filename)
        
        if os.path.exists(save_path):
            checkpoint = torch.load(save_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.train_history = checkpoint.get('train_history', self.train_history)
            print(f"Model loaded from {save_path}")
        else:
            print(f"Model file {save_path} not found")


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance
    """
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs, targets):
        # 计算BCE损失
        bce_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        
        # 计算focal weight
        pt = torch.exp(-bce_loss)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        
        # 应用focal weight
        focal_loss = focal_weight * bce_loss
        
        return focal_loss.mean()


def create_log_anomaly_data_from_csv(csv_file: str, window_size: int = 60, 
                                   step_size: int = 5) -> List[Dict]:
    """
    从CSV文件创建日志异常检测数据
    Args:
        csv_file: CSV文件路径
        window_size: 窗口大小（秒）
        step_size: 步长（秒）
    Returns:
        List[Dict]: 处理后的数据列表
    """
    import pandas as pd
    from datetime import datetime, timedelta
    
    # 读取CSV文件
    df = pd.read_csv(csv_file)
    
    # 确保必要的列存在
    required_columns = ['timestamp', 'parsed_template', 'log_label']
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in CSV file")
    
    # 转换时间戳
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # 按时间排序
    df = df.sort_values('timestamp')
    
    # 创建滑动窗口数据
    window_data = []
    start_time = df['timestamp'].min()
    end_time = df['timestamp'].max()
    
    current_time = start_time
    window_id = 0
    
    while current_time + timedelta(seconds=window_size) <= end_time:
        window_end = current_time + timedelta(seconds=window_size)
        
        # 获取窗口内的数据
        window_df = df[(df['timestamp'] >= current_time) & 
                      (df['timestamp'] < window_end)]
        
        if len(window_df) > 0:
            # 提取模板和参数
            templates = window_df['parsed_template'].fillna("").astype(str).tolist()
            
            # 简化的参数提取（实际应用中需要更复杂的解析）
            import re
            params = []
            for template in templates:
                param_dict = {}
                # 提取数值参数（简化版本）
                numbers = re.findall(r'\d+\.?\d*', template)
                for i, num in enumerate(numbers):
                    param_dict[f'param_{i}'] = float(num)
                params.append(param_dict)
            
            # 确定窗口标签（如果有异常日志则为异常）
            window_label = 1 if window_df['log_label'].sum() > 0 else 0
            
            window_item = {
                'window_id': window_id,
                'timestamp': current_time,
                'templates': templates,
                'params': params,
                'label': window_label,
                'gps_states': None,  # 可以从其他列提取
                'image_states': None  # 可以从其他列提取
            }
            
            window_data.append(window_item)
            window_id += 1
        
        current_time += timedelta(seconds=step_size)
    
    return window_data
