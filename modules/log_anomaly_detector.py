import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict, Counter
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import re
from typing import Dict, List, Tuple, Optional
import pickle
import os
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import warnings
warnings.filterwarnings("ignore")

class TemplateLevelDetector(nn.Module):
    """
    模板级异常检测：罕见度(R) + 参数离群(V) + 语义冲突(S)
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.device = config.device
        
        # 模板统计信息
        self.template_freq = Counter()
        self.template_params_stats = defaultdict(lambda: {'mean': None, 'cov': None, 'gmm': None})
        self.max_freq = 0
        
        # 语义模型
        self.semantic_model = SentenceTransformer('all-MiniLM-L6-v2').to(self.device)
        
        # 关键词字典
        self.ok_keywords = ['ok', 'success', 'normal', 'connected', 'ready', 'started', 'completed']
        self.error_keywords = ['error', 'fail', 'critical', 'warning', 'timeout', 'lost', 'unavailable']
        
        # 权重参数
        self.alpha = config.alpha  # 罕见度权重
        self.beta = config.beta    # 参数离群权重  
        self.gamma = config.gamma  # 语义冲突权重
        
        # 参数统计更新标志
        self.stats_initialized = False
        
    def update_template_stats(self, templates: List[str], params: List[Dict]):
        """更新模板统计信息"""
        # 更新频次统计
        for template in templates:
            self.template_freq[template] += 1
        self.max_freq = max(self.template_freq.values()) if self.template_freq else 1
        
        # 更新参数统计
        for template, param_dict in zip(templates, params):
            if template not in self.template_params_stats:
                continue
                
            # 提取数值参数
            numeric_params = []
            for key, value in param_dict.items():
                if isinstance(value, (int, float)) and not np.isnan(value):
                    numeric_params.append(value)
            
            if len(numeric_params) > 0:
                numeric_params = np.array(numeric_params)
                
                if self.template_params_stats[template]['mean'] is None:
                    self.template_params_stats[template]['mean'] = numeric_params
                    self.template_params_stats[template]['cov'] = np.eye(len(numeric_params))
                else:
                    # 在线更新均值和协方差
                    old_mean = self.template_params_stats[template]['mean']
                    old_cov = self.template_params_stats[template]['cov']
                    
                    # 简化的在线更新（实际应用中可用更精确的方法）
                    new_mean = 0.9 * old_mean + 0.1 * numeric_params
                    diff = numeric_params - new_mean
                    new_cov = 0.9 * old_cov + 0.1 * np.outer(diff, diff)
                    
                    self.template_params_stats[template]['mean'] = new_mean
                    self.template_params_stats[template]['cov'] = new_cov
        
        self.stats_initialized = True
    
    def compute_rareness_score(self, template: str) -> float:
        """计算模板罕见度分数 R"""
        if template not in self.template_freq:
            return 1.0  # 新模板，最高罕见度
        
        freq = self.template_freq[template]
        # 对数平滑的罕见度
        rareness = 1 - np.log(1 + freq) / np.log(1 + self.max_freq)
        return float(rareness)
    
    def compute_value_outlier_score(self, template: str, params: Dict) -> float:
        """计算参数离群分数 V"""
        if template not in self.template_params_stats or not self.stats_initialized:
            return 0.0
        
        stats = self.template_params_stats[template]
        if stats['mean'] is None:
            return 0.0
        
        # 提取数值参数
        numeric_params = []
        for key, value in params.items():
            if isinstance(value, (int, float)) and not np.isnan(value):
                numeric_params.append(value)
        
        if len(numeric_params) == 0:
            return 0.0
        
        numeric_params = np.array(numeric_params)
        mean = stats['mean']
        cov = stats['cov']
        
        # 确保维度匹配
        if len(numeric_params) != len(mean):
            return 0.0
        
        try:
            # 计算马氏距离
            diff = numeric_params - mean
            inv_cov = np.linalg.pinv(cov)  # 使用伪逆避免奇异矩阵
            mahalanobis_dist = np.sqrt(diff.T @ inv_cov @ diff)
            
            # 转换为异常分数 (0-1)
            outlier_score = min(1.0, mahalanobis_dist / 3.0)  # 3-sigma规则
            return float(outlier_score)
        except:
            return 0.0
    
    def compute_semantic_conflict_score(self, template: str, params: Dict, 
                                      gps_state: Optional[Dict] = None, 
                                      image_state: Optional[Dict] = None) -> float:
        """计算语义冲突分数 S"""
        # 提取模板中的关键词
        template_lower = template.lower()
        
        # 检查错误关键词
        has_error_keywords = any(keyword in template_lower for keyword in self.error_keywords)
        has_ok_keywords = any(keyword in template_lower for keyword in self.ok_keywords)
        
        # 基础语义极性
        semantic_polarity = 0.0
        if has_error_keywords:
            semantic_polarity = 1.0
        elif has_ok_keywords:
            semantic_polarity = 0.0
        else:
            # 使用语义模型判断
            try:
                embedding = self.semantic_model.encode([template])
                # 简化的语义判断（实际应用中可训练专门的分类器）
                semantic_polarity = 0.5  # 中性
            except:
                semantic_polarity = 0.5
        
        # 与GPS/图像状态对比
        conflict_score = 0.0
        
        if gps_state is not None:
            # GPS状态冲突检测
            if 'speed' in gps_state and 'speed' in params:
                gps_speed = gps_state['speed']
                log_speed = params.get('speed', 0)
                if abs(gps_speed - log_speed) > 5.0:  # 速度差异过大
                    conflict_score += 0.3
        
        if image_state is not None:
            # 图像状态冲突检测
            if 'obstacle_detected' in template_lower and image_state.get('clear_path', True):
                conflict_score += 0.5
            if 'gps_signal' in template_lower and image_state.get('gps_available', True):
                if 'lost' in template_lower or 'error' in template_lower:
                    conflict_score += 0.4
        
        # 综合语义冲突分数
        total_conflict = semantic_polarity + conflict_score
        return min(1.0, total_conflict)
    
    def forward(self, templates: List[str], params: List[Dict], 
                gps_states: Optional[List[Dict]] = None,
                image_states: Optional[List[Dict]] = None) -> torch.Tensor:
        """
        计算模板级异常分数
        Args:
            templates: 模板列表
            params: 参数字典列表
            gps_states: GPS状态列表（可选）
            image_states: 图像状态列表（可选）
        Returns:
            torch.Tensor: 形状为 (len(templates),) 的异常分数
        """
        scores = []
        
        for i, (template, param_dict) in enumerate(zip(templates, params)):
            gps_state = gps_states[i] if gps_states else None
            image_state = image_states[i] if image_states else None
            
            # 计算三个子分数
            R = self.compute_rareness_score(template)
            V = self.compute_value_outlier_score(template, param_dict)
            S = self.compute_semantic_conflict_score(template, param_dict, gps_state, image_state)
            
            # 加权融合
            instant_score = self.alpha * R + self.beta * V + self.gamma * S
            scores.append(instant_score)
        
        return torch.tensor(scores, dtype=torch.float32, device=self.device)


class SequenceLevelDetector(nn.Module):
    """
    序列级异常检测：HMM转移异常 + Transformer序列建模 + 统计特征
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.device = config.device
        
        # HMM转移矩阵
        self.transition_matrix = defaultdict(lambda: defaultdict(int))
        self.template_counts = Counter()
        
        # Transformer序列模型
        self.hidden_dim = config.hidden_dim
        self.num_layers = config.num_layers
        self.num_heads = config.num_heads
        
        # 模板嵌入层
        self.template_embedding = nn.Embedding(config.vocab_size, self.hidden_dim)
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.num_heads,
            dim_feedforward=self.hidden_dim * 4,
            dropout=config.dropout_rate,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)
        
        # 序列异常分类器
        self.sequence_classifier = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(self.hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # 统计特征提取器
        self.stat_feature_dim = 10  # 统计特征维度
        self.stat_classifier = nn.Sequential(
            nn.Linear(self.stat_feature_dim, 32),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # 权重参数
        self.delta = config.delta  # Transformer权重
        self.epsilon = config.epsilon  # HMM权重
        self.zeta = config.zeta  # 统计特征权重
        
        # 模板到ID的映射
        self.template_to_id = {}
        self.id_to_template = {}
        self.next_template_id = 0
        
    def get_template_id(self, template: str) -> int:
        """获取模板ID，如果不存在则创建新的"""
        if template not in self.template_to_id:
            self.template_to_id[template] = self.next_template_id
            self.id_to_template[self.next_template_id] = template
            self.next_template_id += 1
        return self.template_to_id[template]
    
    def update_transition_matrix(self, template_sequence: List[str]):
        """更新HMM转移矩阵"""
        for i in range(len(template_sequence) - 1):
            current_template = template_sequence[i]
            next_template = template_sequence[i + 1]
            
            self.transition_matrix[current_template][next_template] += 1
            self.template_counts[current_template] += 1
    
    def compute_hmm_anomaly_score(self, template_sequence: List[str]) -> float:
        """计算HMM转移异常分数"""
        if len(template_sequence) < 2:
            return 0.0
        
        total_log_likelihood = 0.0
        valid_transitions = 0
        
        for i in range(len(template_sequence) - 1):
            current_template = template_sequence[i]
            next_template = template_sequence[i + 1]
            
            if current_template in self.transition_matrix:
                transitions = self.transition_matrix[current_template]
                total_count = self.template_counts[current_template]
                
                if next_template in transitions:
                    prob = transitions[next_template] / total_count
                else:
                    prob = 1e-6  # 平滑处理
                
                total_log_likelihood += np.log(prob)
                valid_transitions += 1
        
        if valid_transitions == 0:
            return 0.0
        
        avg_log_likelihood = total_log_likelihood / valid_transitions
        # 转换为异常分数（负对数似然越大，异常分数越高）
        anomaly_score = max(0.0, -avg_log_likelihood / 10.0)  # 归一化
        return min(1.0, anomaly_score)
    
    def compute_transformer_anomaly_score(self, template_sequence: List[str]) -> float:
        """计算Transformer序列异常分数"""
        if len(template_sequence) == 0:
            return 0.0
        
        # 转换为ID序列
        template_ids = [self.get_template_id(template) for template in template_sequence]
        
        # 创建输入张量
        input_ids = torch.tensor(template_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        
        # 模板嵌入
        embeddings = self.template_embedding(input_ids)
        
        # Transformer编码
        with torch.no_grad():
            encoded = self.transformer(embeddings)
            
            # 使用最后一个时间步的输出
            last_hidden = encoded[:, -1, :]
            
            # 分类器预测
            anomaly_score = self.sequence_classifier(last_hidden).item()
        
        return anomaly_score
    
    def extract_statistical_features(self, template_sequence: List[str], 
                                   params: List[Dict]) -> np.ndarray:
        """提取统计特征"""
        features = np.zeros(self.stat_feature_dim)
        
        if len(template_sequence) == 0:
            return features
        
        # 1. 错误级别比率
        error_count = sum(1 for template in template_sequence 
                         if any(keyword in template.lower() for keyword in ['error', 'fail', 'critical']))
        features[0] = error_count / len(template_sequence)
        
        # 2. 重启/降级触发次数
        restart_count = sum(1 for template in template_sequence 
                          if any(keyword in template.lower() for keyword in ['restart', 'reboot', 'reset']))
        features[1] = restart_count / len(template_sequence)
        
        # 3. 状态切换率
        unique_templates = len(set(template_sequence))
        features[2] = unique_templates / len(template_sequence)
        
        # 4. 错误簇滞留时间（连续错误的最大长度）
        max_error_length = 0
        current_error_length = 0
        for template in template_sequence:
            if any(keyword in template.lower() for keyword in ['error', 'fail', 'critical']):
                current_error_length += 1
                max_error_length = max(max_error_length, current_error_length)
            else:
                current_error_length = 0
        features[3] = max_error_length / len(template_sequence)
        
        # 5-10. 参数统计特征
        numeric_params = []
        for param_dict in params:
            for key, value in param_dict.items():
                if isinstance(value, (int, float)) and not np.isnan(value):
                    numeric_params.append(value)
        
        if len(numeric_params) > 0:
            numeric_params = np.array(numeric_params)
            features[4] = np.mean(numeric_params) / 100.0  # 归一化
            features[5] = np.std(numeric_params) / 100.0
            features[6] = np.min(numeric_params) / 100.0
            features[7] = np.max(numeric_params) / 100.0
            features[8] = np.median(numeric_params) / 100.0
            features[9] = len(numeric_params) / len(params) if len(params) > 0 else 0
        
        return features
    
    def compute_statistical_anomaly_score(self, template_sequence: List[str], 
                                        params: List[Dict]) -> float:
        """计算统计特征异常分数"""
        features = self.extract_statistical_features(template_sequence, params)
        features_tensor = torch.tensor(features, dtype=torch.float32, device=self.device).unsqueeze(0)
        
        with torch.no_grad():
            score = self.stat_classifier(features_tensor).item()
        
        return score
    
    def forward(self, template_sequence: List[str], params: List[Dict]) -> Tuple[float, Dict]:
        """
        计算序列级异常分数
        Args:
            template_sequence: 模板序列
            params: 参数列表
        Returns:
            Tuple[float, Dict]: (异常分数, 详细分数字典)
        """
        if len(template_sequence) == 0:
            return 0.0, {}
        
        # 计算三个子分数
        hmm_score = self.compute_hmm_anomaly_score(template_sequence)
        transformer_score = self.compute_transformer_anomaly_score(template_sequence)
        stat_score = self.compute_statistical_anomaly_score(template_sequence, params)
        
        # 加权融合
        sequence_score = (self.delta * transformer_score + 
                         self.epsilon * hmm_score + 
                         self.zeta * stat_score)
        
        detailed_scores = {
            'hmm_score': hmm_score,
            'transformer_score': transformer_score,
            'stat_score': stat_score,
            'sequence_score': sequence_score
        }
        
        return sequence_score, detailed_scores


class LogAnomalyDetector(nn.Module):
    """
    日志异常检测器主类：集成模板级和序列级检测
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.device = config.device
        
        # 两个子检测器
        self.template_detector = TemplateLevelDetector(config)
        self.sequence_detector = SequenceLevelDetector(config)
        
        # 最终融合权重
        self.w1 = config.w1  # 模板级权重
        self.w2 = config.w2  # 序列级权重
        
        # 解释性输出存储
        self.explanation_cache = {}
        
    def update_template_statistics(self, templates: List[str], params: List[Dict]):
        """更新模板统计信息"""
        self.template_detector.update_template_stats(templates, params)
        
        # 更新序列检测器的转移矩阵
        self.sequence_detector.update_transition_matrix(templates)
    
    def compute_window_anomaly_score(self, window_data: Dict) -> Tuple[float, Dict]:
        """
        计算窗口级异常分数
        Args:
            window_data: 包含templates, params, gps_states, image_states的字典
        Returns:
            Tuple[float, Dict]: (异常分数, 解释性信息)
        """
        templates = window_data['templates']
        params = window_data['params']
        gps_states = window_data.get('gps_states', None)
        image_states = window_data.get('image_states', None)
        
        if len(templates) == 0:
            return 0.0, {}
        
        # 模板级异常分数
        template_scores = self.template_detector(
            templates, params, gps_states, image_states
        )
        mean_template_score = torch.mean(template_scores).item()
        
        # 序列级异常分数
        sequence_score, sequence_details = self.sequence_detector(templates, params)
        
        # 最终融合
        final_score = self.w1 * mean_template_score + self.w2 * sequence_score
        
        # 生成解释性信息
        explanation = self._generate_explanation(
            templates, params, template_scores, sequence_details, final_score
        )
        
        return final_score, explanation
    
    def _generate_explanation(self, templates: List[str], params: List[Dict], 
                            template_scores: torch.Tensor, sequence_details: Dict, 
                            final_score: float) -> Dict:
        """生成可解释性输出"""
        explanation = {
            'final_score': final_score,
            'template_level_score': torch.mean(template_scores).item(),
            'sequence_level_score': sequence_details['sequence_score'],
            'top_anomalous_templates': [],
            'top_anomalous_params': [],
            'anomalous_transitions': [],
            'semantic_conflicts': []
        }
        
        # Top-K异常模板
        template_score_pairs = list(zip(templates, template_scores.tolist()))
        template_score_pairs.sort(key=lambda x: x[1], reverse=True)
        explanation['top_anomalous_templates'] = template_score_pairs[:5]
        
        # Top-K异常参数
        param_anomaly_scores = []
        for i, (template, param_dict) in enumerate(zip(templates, params)):
            outlier_score = self.template_detector.compute_value_outlier_score(template, param_dict)
            param_anomaly_scores.append((template, param_dict, outlier_score))
        
        param_anomaly_scores.sort(key=lambda x: x[2], reverse=True)
        explanation['top_anomalous_params'] = param_anomaly_scores[:5]
        
        # 异常转移
        if len(templates) > 1:
            anomalous_transitions = []
            for i in range(len(templates) - 1):
                current_template = templates[i]
                next_template = templates[i + 1]
                
                # 检查转移是否异常
                if current_template in self.sequence_detector.transition_matrix:
                    transitions = self.sequence_detector.transition_matrix[current_template]
                    total_count = self.sequence_detector.template_counts[current_template]
                    
                    if next_template in transitions:
                        prob = transitions[next_template] / total_count
                        if prob < 0.1:  # 低概率转移
                            anomalous_transitions.append({
                                'from': current_template,
                                'to': next_template,
                                'probability': prob,
                                'anomaly_score': 1 - prob
                            })
            
            explanation['anomalous_transitions'] = anomalous_transitions[:5]
        
        # 语义冲突
        semantic_conflicts = []
        for i, (template, param_dict) in enumerate(zip(templates, params)):
            gps_state = window_data.get('gps_states', [None] * len(templates))[i] if window_data.get('gps_states') else None
            image_state = window_data.get('image_states', [None] * len(templates))[i] if window_data.get('image_states') else None
            
            conflict_score = self.template_detector.compute_semantic_conflict_score(
                template, param_dict, gps_state, image_state
            )
            
            if conflict_score > 0.5:  # 高冲突分数
                semantic_conflicts.append({
                    'template': template,
                    'params': param_dict,
                    'conflict_score': conflict_score,
                    'gps_state': gps_state,
                    'image_state': image_state
                })
        
        explanation['semantic_conflicts'] = semantic_conflicts[:5]
        
        return explanation
    
    def forward(self, window_data: Dict) -> Tuple[torch.Tensor, Dict]:
        """
        前向传播
        Args:
            window_data: 窗口数据字典
        Returns:
            Tuple[torch.Tensor, Dict]: (异常分数张量, 解释性信息)
        """
        anomaly_score, explanation = self.compute_window_anomaly_score(window_data)
        
        return torch.tensor([anomaly_score], dtype=torch.float32, device=self.device), explanation


class LogAnomalyConfig:
    """日志异常检测配置类"""
    def __init__(self):
        # 设备配置
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 模板级权重
        self.alpha = 0.3  # 罕见度权重
        self.beta = 0.5   # 参数离群权重
        self.gamma = 0.2  # 语义冲突权重
        
        # 序列级权重
        self.delta = 0.5   # Transformer权重
        self.epsilon = 0.3 # HMM权重
        self.zeta = 0.2   # 统计特征权重
        
        # 最终融合权重
        self.w1 = 0.4  # 模板级权重
        self.w2 = 0.6  # 序列级权重
        
        # Transformer配置
        self.hidden_dim = 128
        self.num_layers = 2
        self.num_heads = 8
        self.dropout_rate = 0.1
        self.vocab_size = 10000  # 最大模板数量
        
        # 训练配置
        self.lr = 1e-4
        self.batch_size = 32
        self.epochs = 100
        
        # 损失权重
        self.lambda_mlm = 0.1  # MLM损失权重
        self.lambda_hmm = 0.1  # HMM正则化权重
