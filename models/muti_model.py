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
class MultiModalModel(nn.Module):
    def __init__(self, args):
        super(MultiModalModel, self).__init__()

        # GPS Model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.input_channels = args.input_channels
        self.conv1_out_channels = args.conv1_out_channels
        self.conv2_out_channels = args.conv2_out_channels
        self.kernel_size = args.kernel_size
        self.padding = args.padding
        self.pool_kernel_size = args.pool_kernel_size
        self.fc1_output_dim = args.fc1_output_dim
        self.dropout_rate = args.dropout_rate

        self.gps_pool = nn.MaxPool1d(kernel_size=self.pool_kernel_size)
        self.gps_conv1 = nn.Conv1d(self.input_channels, self.conv1_out_channels, self.kernel_size, stride=1, padding=self.padding)
        self.gps_conv2 = nn.Conv1d(self.conv1_out_channels, self.conv2_out_channels, self.kernel_size, stride=1, padding=self.padding)

        self.gps_fc1_input_dim = self.conv2_out_channels * (5 // (self.pool_kernel_size * 2))
        self.gps_fc1 = nn.Linear(self.gps_fc1_input_dim, self.fc1_output_dim)
        self.gps_fc2 = nn.Linear(self.fc1_output_dim, 1)
        self.gps_dropout = nn.Dropout(self.dropout_rate)
        self.gps_relu = nn.ReLU()
        self.gps_sigmoid = nn.Sigmoid()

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
            nn.Linear(self.visual_extractor_02_mlp_dim * 2, self.visual_extractor_02_mlp_dim),
            nn.LeakyReLU(),
        )
        self.image_concat2 = nn.Sequential(
            nn.Linear(self.visual_extractor_02_mlp_dim, self.fusion_dim),
            nn.LeakyReLU(),
        )

        self.image_classifier = nn.Sequential(
            # nn.Linear(self.visual_extractor_02_mlp_dim,self.fusion_dim),
            nn.Linear(self.fusion_dim, self.num_classes),
            nn.Softmax(dim=1)
        )

        # 特征图的卷积融合
        self.conv1 = nn.Conv2d(self.visual_extractor_02_mlp_dim, self.fusion_dim, kernel_size=1)
        self.conv2 = nn.Conv2d(self.visual_extractor_02_mlp_dim, self.fusion_dim, kernel_size=1)
        self.conv_fusion = nn.Conv2d(self.fusion_dim * 2, self.fusion_dim * 2, kernel_size=3, padding=1)
        self.image_concat3 = nn.Linear(self.fusion_dim * 2, self.fusion_dim)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.fusion_dim, self.num_classes)
        self.relu = nn.ReLU()

        # Anomaly Detection Model
        self.relu = nn.ReLU()
        self.batch_norm = nn.BatchNorm1d(self.fusion_dim * 2)
        self.dropout = nn.Dropout(self.dropout_rate)
        self.sigmoid = nn.Sigmoid()
        self.image_fc = nn.Linear(self.fusion_dim*2, self.fusion_dim)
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
        x = self.gps_pool(self.gps_relu(self.gps_conv1(gps_inputs)))
        x = self.gps_pool(self.gps_relu(self.gps_conv2(x)))
        x = x.view(x.size(0), -1)  # flatten
        x = self.gps_relu(self.gps_fc1(x))
        x = self.gps_dropout(x)
        gps_feature = x
        gps_label = self.gps_sigmoid(self.gps_fc2(x))
        return gps_feature, gps_label

    def forward_image(self, images):

        patch_feats = self.image_model(images)  # patch_feats: (batch_size, 2048, 7, 7)
        patch_feats_02 = self.image_model_02(images)  # patch_feats_02: (batch_size, 196, 768)
        avg_feats = self.image_avg_fnt(patch_feats).squeeze().reshape(images.size(0),
                                                                      -1)  # avg_feats: (batch_size, 2048)
        batch_size, feat_size, _, _ = patch_feats.shape
        patch_feats = patch_feats.reshape(batch_size, feat_size, -1).permute(0, 2, 1)  # (batch_size, 49, 2048)
        patch_feats_02 = self.patch_reshape(patch_feats.size(1), patch_feats_02)  # (batch_size, 49, 49)
        patch_feats_02 = self.patch_reshape(patch_feats.size(2), patch_feats_02)  # (batch_size, 196, 2048)
        avg_feats_02 = patch_feats_02.mean(dim=1)  # avg_feats_02: (batch_size, 2048)
        avg_feats = self.image_concat1(avg_feats)  # avg_feats: 1024
        avg_feats_02 = self.image_concat1(avg_feats_02)  # avg_feats_02: 1024
        # # 特征图的卷积融合
        avg_feats = avg_feats.unsqueeze(2).unsqueeze(3)  # (batch_size, 1024, 1, 1)
        avg_feats_02 = avg_feats_02.unsqueeze(2).unsqueeze(3)  # (batch_size, 1024, 1, 1)
        feature_map1 = self.conv1(avg_feats)  # 卷积后，形状为 (batch_size, fusion_dim, 1, 1)
        feature_map2 = self.conv2(avg_feats_02)  # 卷积后，形状为 (batch_size, fusion_dim, 1, 1)
        combined_feature_map = torch.cat((feature_map1, feature_map2), dim=1)  # (batch_size, fusion_dim * 2, 1, 1)
        fused_feature_map = self.relu(self.conv_fusion(combined_feature_map))  # (batch_size, fusion_dim * 2, 1, 1)
        image_features = self.pool(fused_feature_map).view(fused_feature_map.size(0),
                                                           -1)  # (batch_size, fusion_dim * 2)
        image_features = self.image_concat3(image_features)
        image_labels = self.fc(image_features)  # (batch_size, num_classes)

        return image_features, image_labels

    def forward_anomaly_detection(self, gps_inputs, img_single_inputs, img_pair_inputs):
        gps_feature, gps_label = self.forward_gps(gps_inputs)
        image_feature_L, image_label_L = self.forward_image(img_single_inputs)
        image_feature_R, image_label_R = self.forward_image(img_pair_inputs)

        fused_image_features = torch.cat((image_feature_L, image_feature_R), dim=1)  # 2倍 256
        image_features = self.relu(self.image_fc(fused_image_features))  # 128
        x = torch.cat((gps_feature, image_features), dim=1)
        x = self.batch_norm(x)
        x = self.attention(x)
        x = self.relu(x)
        x = self.dropout(x)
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



