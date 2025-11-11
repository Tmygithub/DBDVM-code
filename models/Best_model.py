import torch
import torch.nn as nn
import torch.nn.functional as F
from modules.vit_model import ViT
from torchvision import models

class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x):
        x = x.unsqueeze(1)
        b, n, _ = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.view(b, n, self.heads, -1), qkv)
        q = q * self.scale
        sim = torch.einsum('bnhd,bmhd->bhnm', q, k)
        attn = sim.softmax(dim=-1)
        out = torch.einsum('bhnm,bmhd->bnhd', attn, v)
        out = out.view(b, n, -1)
        return self.to_out(out.squeeze(1))

class SelfAttentionFusion(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(SelfAttentionFusion, self).__init__()
        self.self_attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.fc = nn.Linear(embed_dim, embed_dim)

    def forward(self, local_feats, cls_feats):
        local_feats = local_feats.unsqueeze(1)
        attn_local, _ = self.self_attention(local_feats, local_feats, local_feats)
        attn_local = attn_local.squeeze(1)

        cls_feats = cls_feats.unsqueeze(1)
        attn_cls, _ = self.self_attention(cls_feats, cls_feats, cls_feats)
        attn_cls = attn_cls.squeeze(1)

        fused_feats = attn_local + attn_cls
        fused_feats = self.fc(fused_feats)
        return fused_feats

class BestModel(nn.Module):
    def __init__(self, args):
        super(BestModel, self).__init__()
        self.device = args.device
        self.input_channels = args.input_channels
        self.hidden_dim = args.hidden_dim
        self.num_layers = args.num_layers
        self.fc1_output_dim = args.fc1_output_dim
        self.dropout_rate = args.dropout_rate

        self.lstm = nn.LSTM(input_size=self.input_channels, hidden_size=self.hidden_dim,
                            num_layers=self.num_layers, batch_first=True)
        self.fc1 = nn.Linear(self.hidden_dim, self.fc1_output_dim)
        self.fc2 = nn.Linear(self.fc1_output_dim, 1)
        self.dropout = nn.Dropout(self.dropout_rate)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

        self.mode_img = args.mode_img
        self.visual_extractor = args.visual_extractor
        self.visual_extractor_pretrained = args.visual_extractor_pretrained
        self.visual_extractor_02 = args.visual_extractor_02
        self.visual_extractor_02_image_size = args.visual_extractor_02_image_size
        self.visual_extractor_02_patch_size = args.visual_extractor_02_patch_size
        self.visual_extractor_02_num_classes = args.visual_extractor_02_num_classes
        self.visual_extractor_02_dim = args.visual_extractor_02_dim
        self.visual_extractor_02_depth = args.visual_extractor_02_depth
        self.visual_extractor_02_heads = args.visual_extractor_02_heads
        self.visual_extractor_02_dropout = args.visual_extractor_02_dropout
        self.visual_extractor_02_mlp_dim = args.visual_extractor_02_mlp_dim
        self.visual_extractor_02_emd_dropout = args.visual_extractor_02_emd_dropout
        self.fusion_dim = args.fusion_dim
        self.num_classes = args.num_classes

        model = getattr(models, self.visual_extractor)(pretrained=self.visual_extractor_pretrained)
        modules = list(model.children())[:-2]
        self.image_model = nn.Sequential(*modules)

        self.image_model_02 = ViT(image_size=self.visual_extractor_02_image_size,
                                  patch_size=self.visual_extractor_02_patch_size,
                                  num_classes=self.visual_extractor_02_num_classes,
                                  dim=self.visual_extractor_02_dim,
                                  depth=self.visual_extractor_02_depth,
                                  heads=self.visual_extractor_02_heads,
                                  mlp_dim=self.visual_extractor_02_mlp_dim,
                                  pool='cls', channels=3, dim_head=64,
                                  dropout=self.visual_extractor_02_dropout,
                                  emb_dropout=self.visual_extractor_02_emd_dropout)

        self.image_avg_fnt = nn.AdaptiveAvgPool2d((1, 1))
        self.image_resnet_fc = nn.Linear(self.visual_extractor_02_mlp_dim*2, self.visual_extractor_02_mlp_dim)
        self.image_concat2 = nn.Sequential(
            nn.Linear(self.visual_extractor_02_dim, self.visual_extractor_02_mlp_dim),
            nn.LeakyReLU(),
        )
        self.image_concat5 = nn.Sequential(
            nn.Linear(self.visual_extractor_02_mlp_dim, self.fusion_dim),
            nn.LeakyReLU(),
        )
        self.image_concat4 = nn.Sequential(
            nn.Linear(self.fusion_dim * 2, self.fusion_dim),
            nn.LeakyReLU(),
        )
        self.image_classifier = nn.Sequential(
            nn.Linear(self.fusion_dim, self.num_classes),
            nn.Softmax(dim=1)
        )

        self.batch_norm = nn.BatchNorm1d(self.fusion_dim * 2)
        self.dropout = nn.Dropout(self.dropout_rate)
        self.attention = Attention(self.fusion_dim * 2)
        self.self_attention_fusion2 = SelfAttentionFusion(embed_dim=128, num_heads=8)

        self.fc_layers = nn.Sequential(
            nn.LeakyReLU(),
            nn.Linear(self.fusion_dim, 1),
            nn.LeakyReLU(),
        )

        # 新的日志异常检测模块
        from modules.log_anomaly_detector import LogAnomalyDetector, LogAnomalyConfig
        
        # 创建日志异常检测配置
        log_config = LogAnomalyConfig()
        log_config.device = self.device
        
        # 初始化日志异常检测器
        self.log_anomaly_detector = LogAnomalyDetector(log_config)
        
        # 保留原有的简单日志处理作为备用
        self.log_proj_legacy = nn.Sequential(
            nn.Linear(384, self.fusion_dim),
            nn.ReLU()
        )
        self.logs_classifier_legacy = nn.Sequential(
            nn.Linear(self.fusion_dim, 4),
            nn.Softmax(dim=1)
        )
        
        # 新的融合层，支持日志异常分数
        self.final_fusion = nn.Sequential(
            nn.Linear(self.fusion_dim * 2 + 1, self.fusion_dim),  # +1 for log anomaly score
            nn.ReLU()
        )

    def forward_gps(self, gps_inputs):
        gps_inputs = gps_inputs.permute(0, 2, 1)
        lstm_out, _ = self.lstm(gps_inputs)
        lstm_out = lstm_out[:, -1, :]
        x = self.relu(self.fc1(lstm_out))
        x = self.dropout(x)
        gps_feature = x
        gps_label = self.sigmoid(self.fc2(x))
        return gps_feature, gps_label

    def forward_image(self, images):
        local_feats = self.image_model(images)
        local_feats = self.image_avg_fnt(local_feats).squeeze().reshape(images.size(0), -1)
        local_feats = self.image_resnet_fc(local_feats)
        cls_feats, _ = self.image_model_02(images)
        cls_feats = self.image_concat2(cls_feats)
        fused_feats = local_feats + cls_feats
        fused_feats = self.image_concat5(fused_feats)
        image_labels = self.image_classifier(fused_feats)
        return fused_feats, image_labels

    def forward_logs(self, log_feature, templates=None, params=None, gps_states=None, image_states=None):
        """
        新的日志前向传播，支持异常检测
        Args:
            log_feature: BERT特征向量（备用）
            templates: 日志模板列表
            params: 参数字典列表
            gps_states: GPS状态列表
            image_states: 图像状态列表
        """
        if templates is not None and params is not None:
            # 使用新的日志异常检测器
            window_data = {
                'templates': templates,
                'params': params,
                'gps_states': gps_states,
                'image_states': image_states
            }
            
            # 计算异常分数和解释
            log_anomaly_score, explanation = self.log_anomaly_detector(window_data)
            
            # 使用异常分数作为特征
            log_embed = log_anomaly_score.unsqueeze(0).expand(log_feature.size(0), -1)
            
            # 分类器输出（基于异常分数）
            logs_out = torch.sigmoid(log_anomaly_score).unsqueeze(0).expand(log_feature.size(0), -1)
            
            return log_embed, logs_out, explanation
        else:
            # 使用原有的简单处理
            log_embed = self.log_proj_legacy(log_feature)
            logs_out = self.logs_classifier_legacy(log_embed)
            return log_embed, logs_out, None

    def forward_anomaly_detection(self, gps_inputs, img_single_inputs, img_pair_inputs, log_feature, 
                                templates=None, params=None, gps_states=None, image_states=None):
        gps_feature, gps_label = self.forward_gps(gps_inputs)
        image_feature_L, image_label_L = self.forward_image(img_single_inputs)
        image_feature_R, image_label_R = self.forward_image(img_pair_inputs)

        image_features = torch.cat((image_feature_L, image_feature_R), dim=1)
        image_features = self.batch_norm(image_features)
        image_features = self.attention(image_features)
        image_features = self.relu(image_features)
        image_features = self.dropout(image_features)
        image_features = self.image_concat4(image_features)

        x = self.self_attention_fusion2(gps_feature, image_features)

        # 新的日志处理
        log_embed, logs_out, log_explanation = self.forward_logs(
            log_feature, templates, params, gps_states, image_states
        )

        # 融合所有特征（包括日志异常分数）
        if log_explanation is not None:
            # 使用新的日志异常检测结果
            log_anomaly_score = log_embed
            x = torch.cat((x, log_anomaly_score), dim=1)
        else:
            # 使用原有的日志特征
            x = torch.cat((x, log_embed), dim=1)
        
        x = self.final_fusion(x)
        x = self.fc_layers(x)
        x = self.sigmoid(x)

        return gps_label, image_label_L, image_label_R, image_features, x, logs_out, log_explanation

    def forward(self, gps_inputs=None, img_single_inputs=None, img_pair_inputs=None,
                log_feature=None, model_type="all", templates=None, params=None, 
                gps_states=None, image_states=None):
        if model_type == "gps":
            return self.forward_gps(gps_inputs)
        elif model_type == "image":
            return self.forward_image(img_single_inputs)
        elif model_type == "logs":
            return self.forward_logs(log_feature, templates, params, gps_states, image_states)
        elif model_type == "anomaly":
            return self.forward_anomaly_detection(gps_inputs, img_single_inputs, img_pair_inputs, 
                                               log_feature, templates, params, gps_states, image_states)
        else:
            raise ValueError("Mode should be one of 'gps', 'image', 'logs', or 'anomaly_detection'.")
