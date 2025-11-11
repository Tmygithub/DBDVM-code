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
class FusionForImageGps(nn.Module):
    def __init__(self, args):
        super(FusionForImageGps, self).__init__()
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

        self.mlp = nn.Sequential(
            nn.Linear(self.visual_extractor_02_dim, self.fusion_dim),
        )
        self.image_classifier = nn.Sequential(
            nn.Linear(self.fusion_dim, self.num_classes),
            nn.Softmax(dim=1)
        )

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

    def mix_pooling(self,patch_feats):
        # 随机选择最大池化或者平均池化
        if torch.rand(1) < 0.5:
            # 最大池化
            pooled_feats , _ = torch.max(patch_feats, dim=1)
        else:
            # 平均池化
            pooled_feats = patch_feats.mean(dim=1)
        return pooled_feats

    def stochastic_pooling(self, patch_feats):
        """
        对输入特征图进行随机池化，输入维度为 (batch_size, 196, 768)，
        输出维度为 (batch_size, 768)。
        参数:
        patch_feats (Tensor): 输入特征张量，形状为 (batch_size, 196, 768)
        kernel_size (int): 池化窗口大小
        返回:
        Tensor: 池化后的特征，形状为 (batch_size, 768)
        """
        batch_size, num_patches, channels = patch_feats.shape
        # 1. 将 patch_feats 的维度转换为 (batch_size, channels, num_patches)
        patch_feats = patch_feats.permute(0, 2, 1)  # 变成 (batch_size, 768, 196)
        # 2. 对每个通道 (768) 进行池化，每次选择一个patch进行随机池化
        pooled_feats = []
        for i in range(channels):
            # 获取当前通道的特征 (batch_size, 196)
            channel_feats = patch_feats[:, i, :]  # 形状为 (batch_size, 196)
            # 将每个patch的元素除以该区域的和，得到概率矩阵
            patch_sums = channel_feats.sum(dim=1, keepdim=True)  # 每个 batch 的每个 patch 的总和
            patch_sums = patch_sums + 1e-6  # 防止除以零，避免 NaN 或 inf
            probabilities = channel_feats / patch_sums  # 获取概率矩阵
            # 确保概率矩阵中没有负值或 NaN
            probabilities = torch.clamp(probabilities, min=0)  # 将所有负值置为 0
            probabilities = torch.nan_to_num(probabilities, nan=0.0)  # 将 NaN 替换为 0
            # 在每个patch内根据概率随机选择一个元素
            random_indices = torch.multinomial(probabilities, 1)  # 根据概率进行随机选择，返回选择的patch索引
            # 选择对应的值（即随机选择的patch）
            selected_feats = torch.gather(channel_feats, 1, random_indices)  # 获取被选中的特征值
            # 这时 selected_feats 的维度是 (batch_size, 1)，我们将其加到 pooled_feats 列表中
            pooled_feats.append(selected_feats.squeeze(1))  # 去掉多余的维度
        # 3. 组合所有通道的池化结果
        pooled_feats = torch.stack(pooled_feats, dim=1)  # 变成 (batch_size, 768)
        return pooled_feats

    def power_average_pooling(self, patch_feats, power=2):
        """
        对输入特征图进行 Power Average Pooling，输入维度为 (batch_size, 196, 768)，
        输出维度为 (batch_size, 768)。
        参数:
        patch_feats (Tensor): 输入特征张量，形状为 (batch_size, 196, 768)
        power (int): 幂运算的指数，默认为2，表示平方
        返回:
        Tensor: 池化后的特征，形状为 (batch_size, 768)
        """
        batch_size, num_patches, channels = patch_feats.shape
        # 1. 将 patch_feats 的维度转换为 (batch_size, channels, num_patches)
        patch_feats = patch_feats.permute(0, 2, 1)  # 变成 (batch_size, 768, 196)
        # 2. 对每个通道 (768) 进行 Power Average Pooling
        pooled_feats = []
        for i in range(channels):
            # 获取当前通道的特征 (batch_size, 196)
            channel_feats = patch_feats[:, i, :]  # 形状为 (batch_size, 196)
            # 对每个特征的元素进行幂运算
            powered_feats = channel_feats ** power  # 每个 patch 特征的幂运算
            # 对所有 patch 的幂值求平均
            avg_powered_feats = powered_feats.mean(dim=1)  # 计算每个样本的均值，形状为 (batch_size,)
            # 取反幂运算
            final_feats = avg_powered_feats ** (1 / power)  # 对均值进行反幂操作
            # 将计算结果添加到 pooled_feats 列表中
            pooled_feats.append(final_feats)
        # 3. 组合所有通道的池化结果
        pooled_feats = torch.stack(pooled_feats, dim=1)  # 变成 (batch_size, 768)
        return pooled_feats

    def dpp_pooling(self,patch_feats, alpha_init=1.0, lambda_init=1.0, epsilon=1e-6, asym=True):
        """
        实现Detail-Preserving Pooling (DPP池化)
        参数:
        patch_feats (Tensor): 输入特征张量，形状为(batch_size, 196, 768)
        alpha_init (float): α初始化值，控制偏置
        lambda_init (float): λ初始化值，控制奖励函数的指数
        epsilon (float): 避免除以零的小常数
        asym (bool): 是否使用非对称奖励函数，如果为False则使用对称奖励函数

        返回:
        Tensor: 池化后的特征，形状为(batch_size, 768)
        """
        # 获取输入特征的形状
        batch_size, num_patches, channels = patch_feats.shape
        # 初始化 alpha 和 lambda 参数
        alpha = torch.tensor([alpha_init], requires_grad=True, device=patch_feats.device)  # 可训练的偏置参数
        lambda_ = torch.tensor([lambda_init], requires_grad=True, device=patch_feats.device)  # 可训练的奖励参数

        # 计算每个通道的均值 (即 ˜I[p])
        mean_feats = patch_feats.mean(dim=1, keepdim=True)  # 形状为(batch_size, 1, 768)
        # 定义奖励函数
        def reward_function(x, asym=False):
            """
            奖励函数，根据公式(5)和(6)来计算权重。
            """
            if asym:
                # 非对称奖励函数
                return torch.sqrt(torch.clamp(x, min=0) ** 2 + epsilon ** 2)
            else:
                # 对称奖励函数
                return torch.sqrt(x ** 2 + epsilon ** 2)
        # 初始化加权池化的结果
        pooled_feats = []
        # 对每个通道进行处理
        for c in range(channels):
            # 提取当前通道的特征
            channel_feats = patch_feats[:, :, c]  # 形状为(batch_size, 196)
            # 计算每个patch与均值的差异
            diff_feats = channel_feats - mean_feats[:, :, c]  # 形状为(batch_size, 196)
            # 计算奖励
            rewards = reward_function(diff_feats, asym=asym)  # 使用非对称奖励函数
            # 计算权重
            weights = alpha + lambda_ * rewards  # 形状为(batch_size, 196)
            # 归一化权重
            weights = weights / weights.sum(dim=1, keepdim=True)  # 归一化权重，形状为(batch_size, 196)
            # 加权池化，进行加权求和
            pooled_feats_channel = (weights * channel_feats).sum(dim=1)  # 形状为(batch_size,)
            # 将当前通道的池化结果添加到最终结果中
            pooled_feats.append(pooled_feats_channel)
        # 将所有通道的池化结果堆叠成(batch_size, 768)形状
        pooled_feats = torch.stack(pooled_feats, dim=1)  # 形状为(batch_size, 768)
        return pooled_feats

    def local_importance_pooling(self,patch_feats, alpha_init=1.0, lambda_init=1.0, epsilon=1e-6, asym=True):
        """
        实现Local Importance Pooling (LIP) 方法

        参数:
        patch_feats (Tensor): 输入特征张量，形状为(batch_size, 196, 768)
        alpha_init (float): α初始化值，控制偏置
        lambda_init (float): λ初始化值，控制奖励函数的指数
        epsilon (float): 避免除以零的小常数
        asym (bool): 是否使用非对称奖励函数，如果为False则使用对称奖励函数

        返回:
        Tensor: 池化后的特征，形状为(batch_size, 768)
        """
        # 获取输入特征的形状
        batch_size, num_patches, channels = patch_feats.shape
        # 初始化 alpha 和 lambda 参数
        alpha = torch.tensor([alpha_init], requires_grad=True, device=patch_feats.device)  # 可训练的偏置参数
        lambda_ = torch.tensor([lambda_init], requires_grad=True, device=patch_feats.device)  # 可训练的奖励参数
        # 计算每个通道的均值 (即 ˜I[p])
        mean_feats = patch_feats.mean(dim=1, keepdim=True)  # 形状为(batch_size, 1, 768)
        # 定义奖励函数
        def reward_function(x, asym=False):
            """
            奖励函数，根据公式(5)和(6)来计算权重。
            """
            if asym:
                # 非对称奖励函数，放大大于平均激活的部分
                return torch.sqrt(torch.clamp(x, min=0) ** 2 + epsilon ** 2)
            else:
                # 对称奖励函数，平衡激活较大的部分
                return torch.sqrt(x ** 2 + epsilon ** 2)
        # 初始化池化结果的存储
        pooled_feats = []
        # 对每个通道进行池化操作
        for c in range(channels):
            # 提取当前通道的特征 (batch_size, 196)
            channel_feats = patch_feats[:, :, c]
            # 计算每个patch与均值的差异 (batch_size, 196)
            diff_feats = channel_feats - mean_feats[:, :, c]
            # 计算奖励
            rewards = reward_function(diff_feats, asym=asym)  # 使用非对称奖励函数
            # 计算每个patch的权重 (batch_size, 196)
            weights = alpha + lambda_ * rewards  # 权重 = α + λ * 奖励
            # 归一化权重，保证它们的和为1 (batch_size, 196)
            weights = weights / weights.sum(dim=1, keepdim=True)  # 归一化
            # 加权池化，进行加权求和 (batch_size,)
            pooled_feats_channel = (weights * channel_feats).sum(dim=1)  # 对每个通道的patch特征进行加权求和
            # 将当前通道的池化结果添加到池化结果列表中
            pooled_feats.append(pooled_feats_channel)
        # 将所有通道的池化结果堆叠成(batch_size, 768)
        pooled_feats = torch.stack(pooled_feats, dim=1)  # 变成 (batch_size, 768)
        return pooled_feats

    def soft_pooling(patch_feats):
        """
        实现Soft Pooling方法。
        参数:
            patch_feats (Tensor): 输入特征张量，形状为(batch_size, 196, 768)。
        返回:
            Tensor: 经过Soft Pooling后的特征，形状为(batch_size, 768)。
        """
        # 1. 对输入特征进行指数运算，得到每个patch的权重
        exponentiated_feats = torch.exp(patch_feats)  # 形状为(batch_size, 196, 768)
        # 2. 对每个patch的指数特征进行求和，得到归一化因子
        sum_exponentiated = torch.sum(exponentiated_feats, dim=1, keepdim=True)  # 形状为(batch_size, 1, 768)
        # 3. 计算每个patch的softmax权重
        softmax_weights = exponentiated_feats / (sum_exponentiated + 1e-6)  # 避免除零错误
        # 4. 对每个patch特征进行加权求和
        pooled_feats = torch.sum(softmax_weights * patch_feats, dim=1)  # 形状为(batch_size, 768)
        return pooled_feats

    def forward_gps(self, gps_inputs):
        # RNN
        # 输入 GPS 数据维度需要是 (batch_size, seq_len, input_size)
        gps_inputs = gps_inputs.permute(0, 2,
                                        1)  # 从 (batch_size, input_size, seq_len) 变为 (batch_size, seq_len, input_size)

        # 确保输入维度符合 LSTM 的要求
        # LSTM 前向传播
        lstm_out, (hn, cn) = self.lstm(gps_inputs)  # lstm_out: (batch_size, seq_len, hidden_dim) 16,10,128

        lstm_out = lstm_out[:, -1, :]  # (batch_size, hidden_dim) 16,128
        # 全连接层处理
        x = self.relu(self.fc1(lstm_out))
        x = self.dropout(x)
        gps_feature = x
        gps_label = self.sigmoid(self.fc2(x))
        return gps_feature, gps_label

    def forward_image(self, images):
        cls_feats,patch_feats = self.image_model_02(images)  # cls,196  (16,768)  (16,196，768)
        # CLS 特征 cls_feats
        cls_feats = self.mlp(cls_feats) # (16,768)
        # image_features = cls_feats

        # 局部特征聚合
        # avg_feats = patch_feats.mean(dim=1)  # 平均池化，得到的特征维度为 (batch_size, 196，768) -> (batch_size, 768)
        # max_feats, _ = torch.max(patch_feats, dim=1)  # 最大池化
        # mix_feats = self.mix_pooling(patch_feats) # 混合池化
        # stochastic_feats = self.stochastic_pooling(patch_feats)  # 随机池化
        # power_avg_feats = self.power_average_pooling(patch_feats)  # 幂平均池化
        # dp_feats = self.dpp_pooling(patch_feats)  # DPP 池化
        # local_feats = self.local_importance_pooling(patch_feats)  # LIP 池化
        # soft_feats = self.soft_pooling(patch_feats)  # Soft 池化
        # avg_feats = self.mlp(local_feats)
        image_features = cls_feats

        # 全局和局部融合


        # 特征图的卷积融合
        # avg_feats = avg_feats.unsqueeze(2).unsqueeze(3)  # (batch_size, 1024, 1, 1)
        # avg_feats_02 = avg_feats_02.unsqueeze(2).unsqueeze(3)  # (batch_size, 1024, 1, 1)
        # feature_map1 = self.conv1(avg_feats)  # 卷积后，形状为 (batch_size, fusion_dim, 1, 1)
        # feature_map2 = self.conv2(avg_feats_02)  # 卷积后，形状为 (batch_size, fusion_dim, 1, 1)
        # combined_feature_map = torch.cat((feature_map1, feature_map2), dim=1)  # (batch_size, fusion_dim * 2, 1, 1)
        # fused_feature_map = self.relu(self.conv_fusion(combined_feature_map))  # (batch_size, fusion_dim * 2, 1, 1)
        # image_features = self.pool(fused_feature_map).view(fused_feature_map.size(0),
        #                                                    -1)  # (batch_size, fusion_dim * 2)
        # image_features = self.image_concat3(image_features)
        image_labels = self.image_classifier(image_features)  # (batch_size, num_classes)

        return image_features, image_labels

    def forward_anomaly_detection(self, gps_inputs, img_single_inputs, img_pair_inputs):
        gps_feature, gps_label = self.forward_gps(gps_inputs)
        image_feature_L, image_label_L = self.forward_image(img_single_inputs)
        image_feature_R, image_label_R = self.forward_image(img_pair_inputs)

        # # 直接拼接
        fused_image_features = torch.cat((image_feature_L, image_feature_R), dim=1)  # 2倍 256
        image_features = self.relu(self.image_fc(fused_image_features)) #128


        # # 自注意力机制
        x = torch.cat((gps_feature, image_features), dim=1)
        # x = self.batch_norm(x)
        # x = self.attention(x)
        # x = self.relu(x)
        # x = self.dropout(x)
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



