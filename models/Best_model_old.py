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
        # Self-attention for local_feats
        local_feats = local_feats.unsqueeze(1)  # (batch_size, 1, 128)
        attn_local, _ = self.self_attention(local_feats, local_feats, local_feats)
        attn_local = attn_local.squeeze(1)  # (batch_size, 128)

        # Self-attention for cls_feats
        cls_feats = cls_feats.unsqueeze(1)  # (batch_size, 1, 128)
        attn_cls, _ = self.self_attention(cls_feats, cls_feats, cls_feats)
        attn_cls = attn_cls.squeeze(1)  # (batch_size, 128)

        # Combine features
        fused_feats = attn_local + attn_cls  # Element-wise addition
        fused_feats = self.fc(fused_feats)  # Optional: Non-linear transformation
        return fused_feats
class CrossAttentionFusion(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(CrossAttentionFusion, self).__init__()
        self.cross_attention_1 = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.cross_attention_2 = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.fc = nn.Linear(embed_dim, embed_dim)

    def forward(self, local_feats, cls_feats):
        # Cross-attention: local_feats query cls_feats
        local_feats = local_feats.unsqueeze(1)  # (batch_size, 1, 128)
        cls_feats = cls_feats.unsqueeze(1)  # (batch_size, 1, 128)

        # local_feats queries cls_feats
        attn_1, _ = self.cross_attention_1(local_feats, cls_feats, cls_feats)
        attn_1 = attn_1.squeeze(1)  # (batch_size, 128)

        # cls_feats queries local_feats
        attn_2, _ = self.cross_attention_2(cls_feats, local_feats, local_feats)
        attn_2 = attn_2.squeeze(1)  # (batch_size, 128)

        # Combine features
        fused_feats = attn_1 + attn_2  # Element-wise addition
        fused_feats = self.fc(fused_feats)  # Optional: Non-linear transformation
        return fused_feats
# class FeatureFusionModule(nn.Module):
#     def __init__(self, resnet_dim=2048, vit_dim=768, fusion_dim=128):
#         super(FeatureFusionModule, self).__init__()

#         # 1x1 Conv for reducing ResNet feature dimensions
#         self.resnet_reduction = nn.Conv2d(resnet_dim, fusion_dim, kernel_size=1)
        
#         # Fully connected layer for aligning ViT features
#         self.vit_projection = nn.Linear(vit_dim, fusion_dim)

#         # Normalization layers
#         self.resnet_norm = nn.BatchNorm2d(fusion_dim)
#         self.vit_norm = nn.LayerNorm(fusion_dim)

#         # Activation
#         self.activation = nn.ReLU(inplace=True)

#         # Linear layer to reduce fused feature dimensions
#         self.fusion_projection = nn.Linear(2 * fusion_dim, fusion_dim)

#     def forward(self, local_feats, cls_feats):
#         batch_size = local_feats.size(0)

#         # Process ResNet features
#         resnet_feats = self.resnet_reduction(local_feats)  # Shape: (batch_size, fusion_dim, 7, 7)
#         resnet_feats = F.adaptive_avg_pool2d(resnet_feats, (1, 1))  # Global average pooling: (batch_size, fusion_dim, 1, 1)
#         resnet_feats = resnet_feats.view(batch_size, -1)  # Flatten: (batch_size, fusion_dim)
#         resnet_feats = self.resnet_norm(resnet_feats.unsqueeze(2).unsqueeze(3)).squeeze(3).squeeze(2)  # Normalize

#         # Process ViT features
#         vit_feats = self.vit_projection(cls_feats)  # Shape: (batch_size, fusion_dim)
#         vit_feats = self.vit_norm(vit_feats)  # Normalize

#         # Fuse features
#         fused_feats = torch.cat([resnet_feats, vit_feats], dim=1)  # Concatenate along feature dimension
#         fused_feats = self.activation(fused_feats)  # Apply activation

#         # Reduce fused feature dimensions
#         fused_feats = self.fusion_projection(fused_feats)  # Shape: (batch_size, fusion_dim)

#         return fused_feats

class BestModel(nn.Module):
    def __init__(self, args):
        super(BestModel, self).__init__()
        # GPS Model
        # # # RNN
        self.device = args.device  # 设备
        self.input_channels = args.input_channels  # 输入特征数 1
        self.hidden_dim = args.hidden_dim  # LSTM 隐藏层维度 128
        self.num_layers = args.num_layers  # LSTM 层数 2
        self.fc1_output_dim = args.fc1_output_dim  # 第一个全连接层的输出维度 128
        self.dropout_rate = args.dropout_rate  # Dropout 率 0.1
        # 定义 LSTM 层，输入是 GPS 特征，隐藏维度和 LSTM 层数由参数控制
        self.lstm = nn.LSTM(input_size=self.input_channels,
                            hidden_size=self.hidden_dim,
                            num_layers=self.num_layers,
                            batch_first=True)
        # 定义全连接层
        self.fc1 = nn.Linear(self.hidden_dim, self.fc1_output_dim)
        self.fc2 = nn.Linear(self.fc1_output_dim, 1)
        # 定义 Dropout 和激活函数
        self.dropout = nn.Dropout(self.dropout_rate)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

        # Image Model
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
        modules = list(model.children())[:-2]  # 去除最后的全局池化和全连接层
        self.image_model = nn.Sequential(*modules)

        self.image_model_02=ViT(
                                    image_size=self.visual_extractor_02_image_size,
                                    patch_size=self.visual_extractor_02_patch_size,
                                    num_classes=self.visual_extractor_02_num_classes,
                                    dim=self.visual_extractor_02_dim,
                                    depth=self.visual_extractor_02_depth,
                                    heads=self.visual_extractor_02_heads,
                                    mlp_dim=self.visual_extractor_02_mlp_dim,
                                    pool = 'cls', channels = 3, dim_head = 64,
                                    dropout=self.visual_extractor_02_dropout,
                                    emb_dropout=self.visual_extractor_02_emd_dropout)
        self.image_avg_fnt = nn.AdaptiveAvgPool2d((1, 1))

        self.image_concat1 = nn.Sequential(
            nn.Linear(self.visual_extractor_02_mlp_dim * 2, self.visual_extractor_02_mlp_dim),
            nn.LeakyReLU(),
        )

        self.image_concat2 = nn.Sequential(
            nn.Linear(self.visual_extractor_02_dim, self.visual_extractor_02_mlp_dim),
            nn.LeakyReLU(),
        )
        self.image_concat3 = nn.Sequential(
            nn.Linear(self.visual_extractor_02_mlp_dim*2, self.fusion_dim),
            nn.LeakyReLU(),
        )
        self.image_concat4 = nn.Sequential(
            nn.Linear(self.fusion_dim*2, self.fusion_dim),
            nn.LeakyReLU(),
        )
        self.image_concat5 = nn.Sequential(
            nn.Linear(self.visual_extractor_02_mlp_dim, self.fusion_dim),
            nn.LeakyReLU(),
        )
        self.image_concat6 = nn.Sequential(
            nn.Linear(self.fusion_dim*4, self.fusion_dim),
            nn.LeakyReLU(),
        )
        self.image_concat7 = nn.Sequential(
            nn.Linear(self.visual_extractor_02_dim, self.fusion_dim),
            nn.LeakyReLU(),
        )
        self.image_classifier = nn.Sequential(
            nn.Linear(self.fusion_dim, self.num_classes),
            nn.Softmax(dim=1)
        )

        # 特征图的卷积融合
        self.conv1 = nn.Conv2d(self.visual_extractor_02_mlp_dim, self.fusion_dim, kernel_size=1)
        self.conv2 = nn.Conv2d(self.visual_extractor_02_mlp_dim, self.fusion_dim, kernel_size=1)
        self.conv_fusion = nn.Conv2d(self.fusion_dim*2,self.fusion_dim*2, kernel_size=3, padding=1)
        self.image_concat = nn.Linear(self.fusion_dim*2 , self.fusion_dim)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.relu = nn.ReLU()

        # fusion
        self.resnet_reduction = nn.Conv2d(self.visual_extractor_02_mlp_dim*2, self.visual_extractor_02_mlp_dim, kernel_size=1)
        self.resnet_norm = nn.BatchNorm2d(self.visual_extractor_02_mlp_dim)
        self.vit_norm = nn.LayerNorm(self.visual_extractor_02_mlp_dim)
        self.activation = nn.ReLU(inplace=True)

        self.attention = Attention(self.fusion_dim*2)
        self.self_attention_fusion = SelfAttentionFusion(embed_dim=1024, num_heads=8)
        self.cross_attention_fusion = CrossAttentionFusion(embed_dim=1024, num_heads=8)
        # self.fusion_module = FeatureFusionModule(resnet_dim=2048, vit_dim=768, fusion_dim=512)
        self.self_attention_fusion2 = SelfAttentionFusion(embed_dim=128, num_heads=8)
        self.cross_attention_fusion2 = CrossAttentionFusion(embed_dim=128, num_heads=8)

        # Anomaly Detection Model
        self.mode_img_gps = args.mode_img_gps
        self.relu = nn.ReLU()
        self.batch_norm = nn.BatchNorm1d(self.fusion_dim * 2)
        self.dropout = nn.Dropout(self.dropout_rate)
        self.sigmoid = nn.Sigmoid()
        self.image_fc = nn.Linear(self.fusion_dim * 2, self.fusion_dim)
        self.fc_layers = nn.Sequential(
            nn.LeakyReLU(),
            nn.Linear(self.fusion_dim, 1),
            nn.LeakyReLU(),
        )
        self.attention = Attention(self.fusion_dim + self.fusion_dim)

    def patch_reshape(self, size, x):
        _, _, x_dim = x.shape
        linear_layer = nn.Linear(x_dim, size).to(self.device)  # 创建线性层用于维度变换
        x = linear_layer(x)  # 通过线性层转换维度
        return x

    def avg_reshape(self, size, x):
        _, x_dim = x.shape
        linear_layer = nn.Linear(x_dim, size).to(self.device)  # 创建线性层用于维度变换
        x = linear_layer(x)  # 通过线性层转换维度
        return x

    def forward_gps(self, gps_inputs):
        # RNN
        # 输入 GPS 数据维度需要是 (batch_size, seq_len, input_size)
        gps_inputs = gps_inputs.permute(0, 2,
                                        1)  # 从 (batch_size, input_size, seq_len) 变为 (batch_size, seq_len, input_size)
        lstm_out, (hn, cn) = self.lstm(gps_inputs)  # lstm_out: (batch_size, seq_len, hidden_dim) 16,10,128

        lstm_out = lstm_out[:, -1, :]  # (batch_size, hidden_dim) 16,128
        # 全连接层处理
        x = self.relu(self.fc1(lstm_out))
        x = self.dropout(x)
        gps_feature = x
        gps_label = self.sigmoid(self.fc2(x))
        return gps_feature, gps_label

    def forward_image(self, images):
        # ResNet Features
        local_feats = self.image_model(images)  # (batch_size, 2048, 7, 7)
        # local_feats = self.image_avg_fnt(local_feats).squeeze().reshape(images.size(0), -1)  # (batch_size, 2048)\
        # local_feats = self.image_concat1(local_feats)  # (batch_size, 1024)
        local_feats = self.resnet_reduction(local_feats)  # Shape: (batch_size, 1024, 7, 7)
        local_feats = self.image_avg_fnt(local_feats).squeeze().reshape(images.size(0), -1)  
        local_feats = self.resnet_norm(local_feats.unsqueeze(2).unsqueeze(3)).squeeze(3).squeeze(2)  # Normalize
        


        # ViT Features
        cls_feats, _ = self.image_model_02(images)  # cls_feats: (batch_size, 768)
        cls_feats = self.image_concat2(cls_feats)  # (batch_size, 1024)
        cls_feats = self.vit_norm(cls_feats)  # Normalize 

        if self.mode_img == "sum":
            fused_feats = local_feats + cls_feats  # Element-wise sum
            image_features = self.image_concat5(fused_feats)
        elif self.mode_img == "concat":
            fused_feats = torch.cat((local_feats, cls_feats), dim=1)  # Concatenate
            fused_feats = self.activation(fused_feats)  # Apply activation
            image_features = self.image_concat3(fused_feats)
        elif self.mode_img == "self_attention":
            fused_feats = self.self_attention_fusion(local_feats, cls_feats)
            image_features = self.image_concat5(fused_feats)
        elif self.mode_img== "cross_attention":
            fused_feats = self.cross_attention_fusion(local_feats, cls_feats)
            image_features = self.image_concat5(fused_feats)
        elif self.mode_img == "conv":
            local_feats = local_feats.unsqueeze(2).unsqueeze(3)  # (batch_size, 1024, 1, 1)
            cls_feats = cls_feats.unsqueeze(2).unsqueeze(3)  # (batch_size, 1024, 1, 1)
            feature_map1 = self.conv1(local_feats)  # (batch_size, fusion_dim, 1, 1)
            feature_map2 = self.conv2(cls_feats)  # (batch_size, fusion_dim, 1, 1)
            combined_feature_map = torch.cat((feature_map1, feature_map2), dim=1)  # (batch_size, fusion_dim*2, 1, 1)
            fused_feature_map = self.relu(self.conv_fusion(combined_feature_map))  # (batch_size, fusion_dim*2, 1, 1)
            image_features = self.pool(fused_feature_map).view(fused_feature_map.size(0),
                                                               -1)  # (batch_size, fusion_dim*2)
            image_features = self.image_concat4(image_features)
        elif self.mode_img=="fusion":
            local_feats = self.resnet_reduction(local_feats)  # Shape: (batch_size, 128, 7, 7)
            local_feats = self.image_avg_fnt(local_feats).squeeze().reshape(images.size(0), -1)  #(32 128)
            local_feats = self.resnet_norm(local_feats.unsqueeze(2).unsqueeze(3)).squeeze(3).squeeze(2)  # Normalize
            cls_feats = self.image_concat7(cls_feats) # 128
            cls_feats = self.vit_norm(cls_feats)  # Normalize 32,128
            fused_feats = torch.cat([local_feats, cls_feats], dim=1)  # Concatenate along feature dimension 32,256
            fused_feats = self.activation(fused_feats)  # Apply activation
            image_features = self.image_concat4(fused_feats)
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")

        image_labels = self.image_classifier(image_features)  # (batch_size, num_classes)
        return image_features, image_labels

    def forward_anomaly_detection(self, gps_inputs, img_single_inputs, img_pair_inputs):
        gps_feature, gps_label = self.forward_gps(gps_inputs)
        image_feature_L, image_label_L = self.forward_image(img_single_inputs)
        image_feature_R, image_label_R = self.forward_image(img_pair_inputs)

        image_features = image_feature_L

        if self.mode_img_gps == "sum":
            x = gps_feature + image_features  # Element-wise sum
        elif self.mode_img_gps == "concat":
            x = torch.cat((gps_feature, image_features), dim=1)
            x = self.image_concat4(x)
        elif self.mode_img_gps == "self_attention":
            x = self.self_attention_fusion2(gps_feature, image_features)
        elif self.mode_img_gps== "cross_attention":
            x = self.cross_attention_fusion2(gps_feature, image_features)
        elif self.mode_img_gps == "muti":
            x = torch.cat((gps_feature, image_features), dim=1)
            x = self.batch_norm(x)
            x = self.attention(x)
            x = self.relu(x)
            x = self.dropout(x)
            x = self.image_concat4(x)
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")
        x = self.fc_layers(x)
        x = self.sigmoid(x)
        return gps_label, image_label_L, image_label_R, image_features, x

    def forward(self, gps_inputs=None, img_single_inputs=None, img_pair_inputs=None, model_type="all"):
        if model_type == "gps":
            return self.forward_gps(gps_inputs)

        elif model_type == "image":
            return self.forward_image(img_single_inputs)

        elif model_type == "anomaly":
            return self.forward_anomaly_detection(gps_inputs, img_single_inputs, img_pair_inputs)

        else:
            raise ValueError("Mode should be one of 'gps', 'image', or 'anomaly_detection'.")



