import torch
import torch.nn as nn
from vit_pytorch import vit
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
class FusionForImageGps(nn.Module):
    def __init__(self, args):
        super(FusionForImageGps, self).__init__()

        # GPS Model
        # self.device = args.device
        # self.input_channels = args.input_channels
        # self.conv1_out_channels = args.conv1_out_channels
        # self.conv2_out_channels = args.conv2_out_channels
        # self.kernel_size = args.kernel_size
        # self.padding = args.padding
        # self.pool_kernel_size = args.pool_kernel_size
        # self.fc1_output_dim = args.fc1_output_dim
        # self.dropout_rate = args.dropout_rate
        #
        # self.gps_pool = nn.MaxPool1d(kernel_size=self.pool_kernel_size)
        # self.gps_conv1 = nn.Conv1d(self.input_channels, self.conv1_out_channels, self.kernel_size, stride=1, padding=self.padding)
        # self.gps_conv2 = nn.Conv1d(self.conv1_out_channels, self.conv2_out_channels, self.kernel_size, stride=1, padding=self.padding)
        #
        # self.gps_fc1_input_dim = self.conv2_out_channels * (5 // (self.pool_kernel_size * 2))
        # self.gps_fc1 = nn.Linear(self.gps_fc1_input_dim, self.fc1_output_dim)
        # self.gps_fc2 = nn.Linear(self.fc1_output_dim, 1)
        # self.gps_dropout = nn.Dropout(self.dropout_rate)
        # self.gps_relu = nn.ReLU()
        # self.gps_sigmoid = nn.Sigmoid()

        # # # RNN
        self.device = args.device  # 设备
        self.input_channels = args.input_channels  # 输入特征数
        self.hidden_dim = args.hidden_dim  # LSTM 隐藏层维度
        self.num_layers = args.num_layers  # LSTM 层数
        self.fc1_output_dim = args.fc1_output_dim  # 第一个全连接层的输出维度
        self.dropout_rate = args.dropout_rate  # Dropout 率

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
        # model_02 = getattr(models, self.visual_extractor_02)(pretrained=self.visual_extractor_pretrained)
        # modules_02 = list(model_02.children())[:-2]  # 去除最后的全局池化和全连接层
        # self.image_model_02 = nn.Sequential(*modules_02)
        model_02 = getattr(vit, self.visual_extractor_02)(
            image_size=self.visual_extractor_02_image_size,
            patch_size=self.visual_extractor_02_patch_size,
            num_classes=self.visual_extractor_02_num_classes,
            dim=self.visual_extractor_02_dim,
            depth=self.visual_extractor_02_depth,
            heads=self.visual_extractor_02_heads,
            mlp_dim=self.visual_extractor_02_mlp_dim,
            dropout=self.visual_extractor_02_dropout,
            emb_dropout=self.visual_extractor_02_emd_dropout
        )

        modules_02 = list(model_02.children())[:-1]  # 移除 ViT 的分类头
        self.image_model_02 = nn.Sequential(*modules_02)

        self.image_avg_fnt = nn.AdaptiveAvgPool2d((1, 1))

        self.image_concat1 = nn.Sequential(
            nn.Linear(self.visual_extractor_02_mlp_dim * 4, self.visual_extractor_02_mlp_dim),
            nn.LeakyReLU(),
        )
        self.image_concat2 = nn.Sequential(
            nn.Linear(self.visual_extractor_02_mlp_dim, self.fusion_dim),
            nn.LeakyReLU(),
        )
        self.image_concat3 = nn.Sequential(
            nn.Linear(self.fusion_dim * 4, self.fusion_dim),
            nn.LeakyReLU(),
        )
        self.image_concat4 = nn.Sequential(
            nn.Linear(self.visual_extractor_02_mlp_dim * 2, self.fusion_dim),
            nn.LeakyReLU(),
        )
        self.image_concat5 = nn.Sequential(
            nn.Linear(6, self.fusion_dim),
            nn.LeakyReLU(),
        )
        self.image_concat6 = nn.Sequential(
            nn.Linear(self.visual_extractor_02_mlp_dim, self.visual_extractor_02_mlp_dim * 2),
            nn.LeakyReLU(),
        )
        self.image_concat7 = nn.Sequential(
            nn.Linear(self.visual_extractor_02_mlp_dim*2, self.visual_extractor_02_mlp_dim),
            nn.LeakyReLU(),
        )
        self.image_classifier = nn.Sequential(
            # nn.Linear(self.visual_extractor_02_mlp_dim,self.fusion_dim),
            nn.Linear(self.fusion_dim, self.num_classes),
            nn.Softmax(dim=1)
        )

        # 特征加权融合
        self.attention_weights = nn.Parameter(torch.randn(2))
        # 自注意力机制融合
        self.attention_image = Attention(self.visual_extractor_02_mlp_dim)
        # 特征图的卷积融合
        self.conv1 = nn.Conv2d(self.visual_extractor_02_mlp_dim, self.fusion_dim, kernel_size=1)
        self.conv2 = nn.Conv2d(self.visual_extractor_02_mlp_dim, self.fusion_dim, kernel_size=1)
        self.conv_fusion = nn.Conv2d(self.fusion_dim*2,self.fusion_dim*2, kernel_size=3, padding=1)
        self.image_concat3 = nn.Linear(self.fusion_dim*2 , self.fusion_dim)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.relu = nn.ReLU()


        self.attention = Attention(self.fusion_dim + self.fusion_dim)
        # 自注意力机制融合
        self.self_attention_fusion = Attention(self.fusion_dim)
        # 互注意力机制融合
        self.cross_attention_fusion = nn.MultiheadAttention(self.fusion_dim, num_heads=8)
        # 特征图的卷积融合
        self.conv_fusion = nn.Conv2d(self.fusion_dim*2,self.fusion_dim*2, kernel_size=3, padding=1)
        self.image_concat3 = nn.Linear(self.fusion_dim*2 , self.fusion_dim)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.fusion_dim, self.num_classes)
        self.relu = nn.ReLU()
        #  加权融合（Weighted Fusion）
        self.alpha1 = nn.Parameter(torch.tensor(0.5))



        # 互注意力机制融合
        self.gps_linear = nn.Linear(self.fusion_dim, self.fusion_dim*2)
        self.image_linear = nn.Linear(self.fusion_dim, self.fusion_dim*2)
        self.value_proj = nn.Linear(self.fusion_dim, self.fusion_dim)
        self.cross_attention = nn.MultiheadAttention(embed_dim=self.fusion_dim, num_heads=8)
        # 门控机制融合（Gated Fusion）
        self.gps_linear = nn.Linear(self.fusion_dim, self.fusion_dim)
        self.image_linear = nn.Linear(self.fusion_dim, self.fusion_dim)
        self.batch_norm2 = nn.BatchNorm1d(self.fusion_dim)
        self.attention2 = Attention(self.fusion_dim)
        self.fc_layers2 = nn.Sequential(
            nn.LeakyReLU(),
            nn.Linear(self.fusion_dim, 1),
            nn.LeakyReLU(),
        )
        # 多尺度融合
        self.fc_gps = nn.Linear(self.fusion_dim, self.fusion_dim*2)
        self.fc_img = nn.Linear(self.fusion_dim, self.fusion_dim*2)
        self.tanh = nn.Tanh()
        self.log_softmax = nn.LogSoftmax(dim=-1)
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.gamma = nn.Parameter(torch.tensor(1.0))

        # Anomaly Detection Model
        self.relu = nn.ReLU()
        self.batch_norm = nn.BatchNorm1d(self.fusion_dim * 2)
        self.dropout = nn.Dropout(self.dropout_rate)
        self.sigmoid = nn.Sigmoid()
        self.image_fc = nn.Linear(self.fusion_dim * 2, self.fusion_dim)
        self.fc_layers = nn.Sequential(
            nn.LeakyReLU(),
            nn.Linear(self.fusion_dim * 2, self.fusion_dim),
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
        # x = self.gps_pool(self.gps_relu(self.gps_conv1(gps_inputs)))
        # x = self.gps_pool(self.gps_relu(self.gps_conv2(x)))
        # x = x.view(x.size(0), -1)  # flatten
        # x = self.gps_relu(self.gps_fc1(x))
        # x = self.gps_dropout(x)
        # gps_feature = x
        # gps_label = self.gps_sigmoid(self.gps_fc2(x))

        # RNN
        # 输入 GPS 数据维度需要是 (batch_size, seq_len, input_size)
        # 确保输入维度符合 LSTM 的要求
        gps_inputs = gps_inputs.permute(0, 2,
                                        1)  # 从 (batch_size, input_size, seq_len) 变为 (batch_size, seq_len, input_size)

        # LSTM 前向传播
        lstm_out, (hn, cn) = self.lstm(gps_inputs)  # lstm_out: (batch_size, seq_len, hidden_dim)

        # 只取 LSTM 的最后一个时间步输出
        lstm_out = lstm_out[:, -1, :]  # (batch_size, hidden_dim)

        # 全连接层处理
        x = self.relu(self.fc1(lstm_out))
        x = self.dropout(x)
        gps_feature = x
        gps_label = self.sigmoid(self.fc2(x))
        return gps_feature, gps_label

    def forward_image(self, images):
        patch_feats = self.image_model(images)  # patch_feats: (batch_size, 2048, 7, 7)
        patch_feats_02 = self.image_model_02(images)  # patch_feats_02: (batch_size, 196, 768)
        avg_feats = self.image_avg_fnt(patch_feats).squeeze().reshape(images.size(0),
                                                                      -1)  # avg_feats: (batch_size, 2048)
        # avg_feats_02 = self.image_avg_fnt(patch_feats_02).squeeze().reshape(images.size(0),
        #                                                                     -1)  # avg_feats: (batch_size, 2048)
        # avg_feats = self.image_concat7(avg_feats)  # 1024
        # avg_feats_02 = self.image_concat7(avg_feats_02)  # 1024
        batch_size, feat_size, _, _ = patch_feats.shape
        patch_feats = patch_feats.reshape(batch_size, feat_size, -1).permute(0, 2, 1)  # (batch_size, 49, 2048)
        patch_feats_02 = self.patch_reshape(patch_feats.size(1), patch_feats_02)  # (batch_size, 49, 49)
        patch_feats_02 = self.patch_reshape(patch_feats.size(2), patch_feats_02)  # (batch_size, 196, 2048)
        avg_feats_02 = patch_feats_02.mean(dim=1)  # avg_feats_02: (batch_size, 2048)
        avg_feats = self.image_concat7(avg_feats)  # 1024
        avg_feats_02 = self.image_concat7(avg_feats_02)  # 1024

        # 自注意力融合
        image_features = torch.cat((avg_feats, avg_feats_02), dim=1)  # combined_feats: 2048
        image_features = self.image_concat7(image_features)  #2048-1024
        image_features = self.attention_image(image_features)# 1024
        image_features = self.image_concat2(image_features)  # 128
        image_features = self.relu(image_features)
        image_labels = self.image_classifier(image_features)  # (batch_size, num_classes)

        # # # # 特征图的卷积融合
        # avg_feats = avg_feats.unsqueeze(2).unsqueeze(3)  # (batch_size, 1024, 1, 1)
        # avg_feats_02 = avg_feats_02.unsqueeze(2).unsqueeze(3)  # (batch_size, 1024, 1, 1)
        # feature_map1 = self.conv1(avg_feats)  # 卷积后，形状为 (batch_size, fusion_dim, 1, 1)
        # feature_map2 = self.conv2(avg_feats_02)  # 卷积后，形状为 (batch_size, fusion_dim, 1, 1)
        # combined_feature_map = torch.cat((feature_map1, feature_map2), dim=1)  # (batch_size, fusion_dim * 2, 1, 1)
        # fused_feature_map = self.relu(self.conv_fusion(combined_feature_map))  # (batch_size, fusion_dim * 2, 1, 1)
        # image_features = self.pool(fused_feature_map).view(fused_feature_map.size(0),
        #                                                    -1)  # (batch_size, fusion_dim * 2)
        # image_features = self.image_concat3(image_features)
        # image_labels = self.image_classifier(image_features)  # (batch_size, num_classes)

        return image_features, image_labels

    def forward_anomaly_detection(self, gps_inputs, img_single_inputs, img_pair_inputs):
        gps_feature, gps_label = self.forward_gps(gps_inputs)
        image_feature_L, image_label_L = self.forward_image(img_single_inputs)
        image_feature_R, image_label_R = self.forward_image(img_pair_inputs)

        # 左右视图特征融合

        # # 直接拼接
        fused_image_features = torch.cat((image_feature_L, image_feature_R), dim=1)  # 2倍 256
        image_features = self.relu(self.image_fc(fused_image_features)) #128

        # 自注意力机制融合
        # fused_image_features_L = self.self_attention_fusion(image_feature_L)
        # fused_image_features_R = self.self_attention_fusion(image_feature_R)
        # fused_image_features = torch.cat((fused_image_features_L, fused_image_features_R), dim=1)  # 2倍 256
        # image_features = self.relu(self.image_fc(fused_image_features)) #128

        # 特征图的卷积融合
        # image_feature_L = image_feature_L.unsqueeze(2).unsqueeze(3)  # (batch_size, 128, 1, 1)
        # image_feature_R = image_feature_R.unsqueeze(2).unsqueeze(3)  # (batch_size, 128, 1, 1)
        # combined_feature_map = torch.cat((image_feature_L, image_feature_R), dim=1)  # (batch_size, fusion_dim * 2, 1, 1)
        # fused_feature_map = self.relu(self.conv_fusion(combined_feature_map))  # (batch_size, fusion_dim * 2, 1, 1)
        # fused_image_features = self.pool(fused_feature_map).view(fused_feature_map.size(0),
        #                                                    -1)  # (batch_size, fusion_dim * 2)
        # fused_image_features = self.image_concat3(fused_image_features)
        # gps_feature = self.dropout(gps_feature)
        # image_features = self.dropout(fused_image_features)

        # gps+image

        # 直接连接
        # x = torch.cat((gps_feature, image_features), dim=1)
        # x = self.fc_layers(x)
        # x = self.sigmoid(x)

        # # 自注意力机制
        # x = torch.cat((gps_feature, image_features), dim=1)
        # # x = self.batch_norm(x)
        # x = self.attention(x)
        # # x = self.relu(x)
        # # x = self.dropout(x)
        # x = self.fc_layers(x)
        # x = self.sigmoid(x)

        # 互注意力机制融合
        query = self.gps_linear(gps_feature).unsqueeze(0)  # [1, batch_size, 128]
        key = self.image_linear(image_features).unsqueeze(0)  # [1, batch_size, 128]
        value = self.value_proj(image_features).unsqueeze(0)  # [1, batch_size, 128]
        attn_output, _ = self.cross_attention(query, key, value)  # [1, batch_size, 128]
        fused_feature = attn_output.squeeze(0)
        x = self.fc_layers2(fused_feature)
        x = self.sigmoid(x)

        # 门控机制融合（Gated Fusion）
        # gps_weight = torch.sigmoid(self.gps_linear(gps_feature))  # [batch_size, 128]
        # image_weight = torch.sigmoid(self.image_linear(image_features))  # [batch_size, 128]
        # gated_gps = gps_weight * gps_feature  # [batch_size, 128]
        # gated_image = image_weight * image_features  # [batch_size, 128]
        # fused_feature = gated_gps + gated_image  # [batch_size, 128]
        # x = self.batch_norm2(fused_feature)
        # x = self.attention2(x)
        # x = self.fc_layers2(fused_feature)
        # x = self.sigmoid(x)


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



