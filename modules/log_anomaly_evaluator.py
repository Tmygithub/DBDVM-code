import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve, confusion_matrix
)
import pandas as pd
import json
import os
from datetime import datetime

class LogAnomalyEvaluator:
    """
    日志异常检测评估器
    提供全面的评估指标和可解释性分析
    """
    def __init__(self, config):
        self.config = config
        self.results_history = []
        
    def evaluate_model(self, model, dataloader, device) -> Dict:
        """
        评估模型性能
        Args:
            model: 训练好的模型
            dataloader: 测试数据加载器
            device: 设备
        Returns:
            Dict: 评估结果
        """
        model.eval()
        
        all_predictions = []
        all_labels = []
        all_explanations = []
        all_anomaly_scores = []
        
        with torch.no_grad():
            for batch in dataloader:
                batch_predictions = []
                batch_labels = []
                batch_explanations = []
                batch_scores = []
                
                for item in batch:
                    # 准备数据
                    window_data = {
                        'templates': item['templates'],
                        'params': item['params'],
                        'gps_states': item.get('gps_states'),
                        'image_states': item.get('image_states')
                    }
                    
                    # 前向传播
                    anomaly_score, explanation = model(window_data)
                    
                    # 收集结果
                    prediction = 1 if anomaly_score.item() > 0.5 else 0
                    batch_predictions.append(prediction)
                    batch_labels.append(item['label'])
                    batch_explanations.append(explanation)
                    batch_scores.append(anomaly_score.item())
                
                all_predictions.extend(batch_predictions)
                all_labels.extend(batch_labels)
                all_explanations.extend(batch_explanations)
                all_anomaly_scores.extend(batch_scores)
        
        # 计算评估指标
        metrics = self._compute_comprehensive_metrics(all_labels, all_predictions, all_anomaly_scores)
        
        # 生成可解释性报告
        explanation_report = self._generate_explanation_report(all_explanations, all_labels, all_predictions)
        
        # 保存结果
        results = {
            'metrics': metrics,
            'explanation_report': explanation_report,
            'predictions': all_predictions,
            'labels': all_labels,
            'anomaly_scores': all_anomaly_scores,
            'explanations': all_explanations,
            'timestamp': datetime.now().isoformat()
        }
        
        self.results_history.append(results)
        return results
    
    def _compute_comprehensive_metrics(self, labels: List, predictions: List, scores: List) -> Dict:
        """计算全面的评估指标"""
        labels = np.array(labels)
        predictions = np.array(predictions)
        scores = np.array(scores)
        
        # 基础分类指标
        accuracy = accuracy_score(labels, predictions)
        precision = precision_score(labels, predictions, zero_division=0)
        recall = recall_score(labels, predictions, zero_division=0)
        f1 = f1_score(labels, predictions, zero_division=0)
        
        # ROC AUC
        try:
            roc_auc = roc_auc_score(labels, scores)
        except:
            roc_auc = 0.0
        
        # 混淆矩阵
        cm = confusion_matrix(labels, predictions)
        
        # 计算更多指标
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        # FPR, FNR
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        # 平衡准确率
        balanced_accuracy = (sensitivity + specificity) / 2
        
        # Matthews相关系数
        mcc = ((tp * tn) - (fp * fn)) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) if (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) > 0 else 0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'specificity': specificity,
            'sensitivity': sensitivity,
            'fpr': fpr,
            'fnr': fnr,
            'balanced_accuracy': balanced_accuracy,
            'matthews_correlation': mcc,
            'confusion_matrix': cm.tolist(),
            'true_positives': int(tp),
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn)
        }
    
    def _generate_explanation_report(self, explanations: List, labels: List, predictions: List) -> Dict:
        """生成可解释性报告"""
        report = {
            'summary': {},
            'template_analysis': {},
            'parameter_analysis': {},
            'sequence_analysis': {},
            'semantic_conflicts': {},
            'case_studies': []
        }
        
        # 统计信息
        total_samples = len(explanations)
        anomaly_samples = sum(labels)
        detected_anomalies = sum(predictions)
        
        report['summary'] = {
            'total_samples': total_samples,
            'true_anomalies': anomaly_samples,
            'detected_anomalies': detected_anomalies,
            'detection_rate': detected_anomalies / total_samples if total_samples > 0 else 0,
            'anomaly_rate': anomaly_samples / total_samples if total_samples > 0 else 0
        }
        
        # 模板分析
        all_templates = []
        template_scores = []
        
        for explanation in explanations:
            if explanation and 'top_anomalous_templates' in explanation:
                for template, score in explanation['top_anomalous_templates']:
                    all_templates.append(template)
                    template_scores.append(score)
        
        if all_templates:
            template_df = pd.DataFrame({
                'template': all_templates,
                'score': template_scores
            })
            
            report['template_analysis'] = {
                'top_anomalous_templates': template_df.groupby('template')['score'].agg(['mean', 'count', 'max']).to_dict(),
                'template_frequency': template_df['template'].value_counts().to_dict(),
                'avg_template_score': template_df['score'].mean()
            }
        
        # 参数分析
        all_params = []
        param_scores = []
        
        for explanation in explanations:
            if explanation and 'top_anomalous_params' in explanation:
                for template, params, score in explanation['top_anomalous_params']:
                    all_params.append((template, params))
                    param_scores.append(score)
        
        if all_params:
            param_df = pd.DataFrame({
                'template': [item[0] for item in all_params],
                'params': [str(item[1]) for item in all_params],
                'score': param_scores
            })
            
            report['parameter_analysis'] = {
                'avg_param_score': param_df['score'].mean(),
                'max_param_score': param_df['score'].max(),
                'param_score_distribution': param_df['score'].describe().to_dict()
            }
        
        # 序列分析
        sequence_scores = []
        hmm_scores = []
        transformer_scores = []
        stat_scores = []
        
        for explanation in explanations:
            if explanation:
                if 'sequence_level_score' in explanation:
                    sequence_scores.append(explanation['sequence_level_score'])
                
                # 提取子分数
                for key in ['hmm_score', 'transformer_score', 'stat_score']:
                    if key in explanation:
                        if key == 'hmm_score':
                            hmm_scores.append(explanation[key])
                        elif key == 'transformer_score':
                            transformer_scores.append(explanation[key])
                        elif key == 'stat_score':
                            stat_scores.append(explanation[key])
        
        report['sequence_analysis'] = {
            'avg_sequence_score': np.mean(sequence_scores) if sequence_scores else 0,
            'avg_hmm_score': np.mean(hmm_scores) if hmm_scores else 0,
            'avg_transformer_score': np.mean(transformer_scores) if transformer_scores else 0,
            'avg_stat_score': np.mean(stat_scores) if stat_scores else 0
        }
        
        # 语义冲突分析
        conflict_count = 0
        total_conflicts = 0
        
        for explanation in explanations:
            if explanation and 'semantic_conflicts' in explanation:
                conflicts = explanation['semantic_conflicts']
                if conflicts:
                    conflict_count += 1
                    total_conflicts += len(conflicts)
        
        report['semantic_conflicts'] = {
            'samples_with_conflicts': conflict_count,
            'total_conflicts': total_conflicts,
            'avg_conflicts_per_sample': total_conflicts / total_samples if total_samples > 0 else 0
        }
        
        # 案例研究
        report['case_studies'] = self._generate_case_studies(explanations, labels, predictions)
        
        return report
    
    def _generate_case_studies(self, explanations: List, labels: List, predictions: List, 
                             num_cases: int = 5) -> List[Dict]:
        """生成案例研究"""
        case_studies = []
        
        # 找到最有趣的案例
        interesting_cases = []
        
        for i, (explanation, label, prediction) in enumerate(zip(explanations, labels, predictions)):
            if explanation:
                score = explanation.get('final_score', 0)
                
                # 选择高分数或误分类的案例
                if score > 0.8 or (label != prediction):
                    interesting_cases.append((i, explanation, label, prediction, score))
        
        # 按分数排序
        interesting_cases.sort(key=lambda x: x[4], reverse=True)
        
        # 选择前几个案例
        for i, (idx, explanation, label, prediction, score) in enumerate(interesting_cases[:num_cases]):
            case_study = {
                'case_id': i + 1,
                'sample_index': idx,
                'true_label': int(label),
                'predicted_label': int(prediction),
                'anomaly_score': score,
                'correct_prediction': label == prediction,
                'explanation': explanation
            }
            case_studies.append(case_study)
        
        return case_studies
    
    def plot_evaluation_results(self, results: Dict, save_path: Optional[str] = None):
        """绘制评估结果图表"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Log Anomaly Detection Evaluation Results', fontsize=16)
        
        # 1. 混淆矩阵
        cm = np.array(results['metrics']['confusion_matrix'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
        axes[0, 0].set_title('Confusion Matrix')
        axes[0, 0].set_xlabel('Predicted')
        axes[0, 0].set_ylabel('Actual')
        
        # 2. ROC曲线
        labels = results['labels']
        scores = results['anomaly_scores']
        fpr, tpr, _ = roc_curve(labels, scores)
        axes[0, 1].plot(fpr, tpr, label=f'ROC Curve (AUC = {results["metrics"]["roc_auc"]:.3f})')
        axes[0, 1].plot([0, 1], [0, 1], 'k--', label='Random')
        axes[0, 1].set_xlabel('False Positive Rate')
        axes[0, 1].set_ylabel('True Positive Rate')
        axes[0, 1].set_title('ROC Curve')
        axes[0, 1].legend()
        
        # 3. Precision-Recall曲线
        precision, recall, _ = precision_recall_curve(labels, scores)
        axes[0, 2].plot(recall, precision, label='Precision-Recall Curve')
        axes[0, 2].set_xlabel('Recall')
        axes[0, 2].set_ylabel('Precision')
        axes[0, 2].set_title('Precision-Recall Curve')
        axes[0, 2].legend()
        
        # 4. 异常分数分布
        normal_scores = [scores[i] for i, label in enumerate(labels) if label == 0]
        anomaly_scores = [scores[i] for i, label in enumerate(labels) if label == 1]
        
        axes[1, 0].hist(normal_scores, bins=30, alpha=0.7, label='Normal', color='blue')
        axes[1, 0].hist(anomaly_scores, bins=30, alpha=0.7, label='Anomaly', color='red')
        axes[1, 0].set_xlabel('Anomaly Score')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Score Distribution')
        axes[1, 0].legend()
        
        # 5. 指标雷达图
        metrics = results['metrics']
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Specificity', 'Sensitivity']
        metric_values = [
            metrics['accuracy'], metrics['precision'], metrics['recall'],
            metrics['f1_score'], metrics['specificity'], metrics['sensitivity']
        ]
        
        angles = np.linspace(0, 2 * np.pi, len(metric_names), endpoint=False).tolist()
        metric_values += metric_values[:1]  # 闭合图形
        angles += angles[:1]
        
        axes[1, 1].plot(angles, metric_values, 'o-', linewidth=2)
        axes[1, 1].fill(angles, metric_values, alpha=0.25)
        axes[1, 1].set_xticks(angles[:-1])
        axes[1, 1].set_xticklabels(metric_names)
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].set_title('Performance Metrics Radar')
        axes[1, 1].grid(True)
        
        # 6. 模板异常分数分布
        template_scores = []
        for explanation in results['explanations']:
            if explanation and 'top_anomalous_templates' in explanation:
                for _, score in explanation['top_anomalous_templates']:
                    template_scores.append(score)
        
        if template_scores:
            axes[1, 2].hist(template_scores, bins=30, alpha=0.7, color='green')
            axes[1, 2].set_xlabel('Template Anomaly Score')
            axes[1, 2].set_ylabel('Frequency')
            axes[1, 2].set_title('Template Score Distribution')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Evaluation plots saved to {save_path}")
        
        plt.show()
    
    def save_results(self, results: Dict, save_path: str):
        """保存评估结果"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # 保存为JSON格式
        json_path = save_path.replace('.json', '_results.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # 保存为CSV格式（指标部分）
        csv_path = save_path.replace('.json', '_metrics.csv')
        metrics_df = pd.DataFrame([results['metrics']])
        metrics_df.to_csv(csv_path, index=False)
        
        # 保存案例研究
        if results['explanation_report']['case_studies']:
            case_studies_path = save_path.replace('.json', '_case_studies.json')
            with open(case_studies_path, 'w', encoding='utf-8') as f:
                json.dump(results['explanation_report']['case_studies'], f, indent=2, ensure_ascii=False)
        
        print(f"Results saved to {json_path}")
        print(f"Metrics saved to {csv_path}")
        if results['explanation_report']['case_studies']:
            print(f"Case studies saved to {case_studies_path}")
    
    def generate_summary_report(self, results: Dict) -> str:
        """生成文本摘要报告"""
        metrics = results['metrics']
        explanation_report = results['explanation_report']
        
        report = f"""
# Log Anomaly Detection Evaluation Report

## Summary
- **Total Samples**: {explanation_report['summary']['total_samples']}
- **True Anomalies**: {explanation_report['summary']['true_anomalies']}
- **Detected Anomalies**: {explanation_report['summary']['detected_anomalies']}
- **Detection Rate**: {explanation_report['summary']['detection_rate']:.2%}
- **Anomaly Rate**: {explanation_report['summary']['anomaly_rate']:.2%}

## Performance Metrics
- **Accuracy**: {metrics['accuracy']:.4f}
- **Precision**: {metrics['precision']:.4f}
- **Recall**: {metrics['recall']:.4f}
- **F1-Score**: {metrics['f1_score']:.4f}
- **ROC AUC**: {metrics['roc_auc']:.4f}
- **Specificity**: {metrics['specificity']:.4f}
- **Sensitivity**: {metrics['sensitivity']:.4f}
- **Balanced Accuracy**: {metrics['balanced_accuracy']:.4f}
- **Matthews Correlation**: {metrics['matthews_correlation']:.4f}

## Confusion Matrix
- **True Positives**: {metrics['true_positives']}
- **True Negatives**: {metrics['true_negatives']}
- **False Positives**: {metrics['false_positives']}
- **False Negatives**: {metrics['false_negatives']}

## Template Analysis
- **Average Template Score**: {explanation_report['template_analysis'].get('avg_template_score', 0):.4f}
- **Unique Templates**: {len(explanation_report['template_analysis'].get('template_frequency', {}))}

## Sequence Analysis
- **Average Sequence Score**: {explanation_report['sequence_analysis']['avg_sequence_score']:.4f}
- **Average HMM Score**: {explanation_report['sequence_analysis']['avg_hmm_score']:.4f}
- **Average Transformer Score**: {explanation_report['sequence_analysis']['avg_transformer_score']:.4f}
- **Average Statistical Score**: {explanation_report['sequence_analysis']['avg_stat_score']:.4f}

## Semantic Conflicts
- **Samples with Conflicts**: {explanation_report['semantic_conflicts']['samples_with_conflicts']}
- **Total Conflicts**: {explanation_report['semantic_conflicts']['total_conflicts']}
- **Average Conflicts per Sample**: {explanation_report['semantic_conflicts']['avg_conflicts_per_sample']:.2f}

## Case Studies
Found {len(explanation_report['case_studies'])} interesting cases for detailed analysis.

Generated on: {results['timestamp']}
        """
        
        return report
