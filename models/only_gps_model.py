import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
from sklearn.cluster import DBSCAN
from sklearn.metrics import pairwise_distances_argmin_min
import numpy as np
class OnlyGpsModel(nn.Module):
    def __init__(self, args):
        super(OnlyGpsModel, self).__init__()
        # # CNN
        # self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # self.input_channels = args.input_channels
        # self.conv1_out_channels = args.conv1_out_channels
        # self.conv2_out_channels = args.conv2_out_channels
        # self.kernel_size = args.kernel_size
        # self.padding = args.padding
        # self.pool_kernel_size = args.pool_kernel_size
        # self.fc1_output_dim = args.fc1_output_dim
        # self.dropout_rate = args.dropout_rate
        # self.gps_pool = nn.MaxPool1d(kernel_size=self.pool_kernel_size)
        # self.gps_conv1 = nn.Conv1d(self.input_channels, self.conv1_out_channels, self.kernel_size, stride=1, padding=self.padding)
        # self.gps_conv2 = nn.Conv1d(self.conv1_out_channels, self.conv2_out_channels, self.kernel_size, stride=1, padding=self.padding)
        # self.gps_fc1_input_dim = self.conv2_out_channels * (5 // (self.pool_kernel_size * 2))
        # self.gps_fc1 = nn.Linear(self.gps_fc1_input_dim, self.fc1_output_dim)
        # self.gps_fc2 = nn.Linear(self.fc1_output_dim, 1)
        # self.gps_dropout = nn.Dropout(self.dropout_rate)
        # self.gps_relu = nn.ReLU()
        # self.gps_sigmoid = nn.Sigmoid()

        # # RNN
        # self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # self.input_channels = args.input_channels  # 输入特征数
        # self.hidden_dim = args.hidden_dim  # LSTM 隐藏层维度
        # self.num_layers = args.num_layers  # LSTM 层数
        # self.fc1_output_dim = args.fc1_output_dim  # 第一个全连接层的输出维度
        # self.dropout_rate = args.dropout_rate  # Dropout 率
        
        # # 定义 LSTM 层，输入是 GPS 特征，隐藏维度和 LSTM 层数由参数控制
        # self.lstm = nn.LSTM(input_size=self.input_channels,
        #                     hidden_size=self.hidden_dim,
        #                     num_layers=self.num_layers,
        #                     batch_first=True)
        
        # # 定义全连接层
        # self.fc1 = nn.Linear(self.hidden_dim, self.fc1_output_dim)
        # self.fc2 = nn.Linear(self.fc1_output_dim, 1)
        
        # # 定义 Dropout 和激活函数
        # self.dropout = nn.Dropout(self.dropout_rate)
        # self.relu = nn.ReLU()
        # self.sigmoid = nn.Sigmoid()

        # K-means
        # K-means Parameters
        self.num_clusters = args.num_clusters  # K-means的聚类数
        self.anomaly_threshold = args.anomaly_threshold  # 判断异常的距离阈值
        
        # 初始化 K-means 模型
        self.kmeans = KMeans(n_clusters=self.num_clusters, random_state=42)

        DBSCAN
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # DBSCAN 参数
        self.eps = args.eps  # DBSCAN 的邻域半径
        self.min_samples = args.min_samples  # 一个核心点的最小邻居数量
        self.anomaly_threshold = args.anomaly_threshold  # 用于判断是否为异常的阈值
        
        # 初始化 DBSCAN 模型
        self.dbscan = DBSCAN(eps=self.eps, min_samples=self.min_samples)


    def forward_gps(self, gps_inputs):
        # # CNN
        # x = self.gps_pool(self.gps_relu(self.gps_conv1(gps_inputs)))
        # x = self.gps_pool(self.gps_relu(self.gps_conv2(x)))
        # x = x.view(x.size(0), -1)  # flatten
        # x = self.gps_relu(self.gps_fc1(x))
        # x = self.gps_dropout(x)
        # gps_feature = x
        # gps_label = self.gps_sigmoid(self.gps_fc2(x))

        # # RNN
        # # 输入 GPS 数据维度需要是 (batch_size, seq_len, input_size)
        # # 确保输入维度符合 LSTM 的要求
        # gps_inputs = gps_inputs.permute(0, 2,
        #                                 1)  # 从 (batch_size, input_size, seq_len) 变为 (batch_size, seq_len, input_size)
        
        # # LSTM 前向传播
        # lstm_out, (hn, cn) = self.lstm(gps_inputs)  # lstm_out: (batch_size, seq_len, hidden_dim)
        
        # # 只取 LSTM 的最后一个时间步输出
        # lstm_out = lstm_out[:, -1, :]  # (batch_size, hidden_dim)
        
        # # 全连接层处理
        # x = self.relu(self.fc1(lstm_out))
        # x = self.dropout(x)
        # gps_feature = x
        # gps_label = self.sigmoid(self.fc2(x))

        # K-means
        # # gps_inputs: shape (batch_size, num_features, seq_len)
        # # 由于K-means 处理的是二维数据，所以我们要将输入数据展平为二维
        batch_size, num_features, seq_len = gps_inputs.shape
        gps_inputs_reshaped = gps_inputs.view(batch_size, -1)  # 将输入展平为 (batch_size, num_features * seq_len)
        
        # 训练 K-means 模型
        if not hasattr(self, 'kmeans_trained'):
            self.kmeans.fit(gps_inputs_reshaped.detach().cpu().numpy())
            self.kmeans_trained = True
        
        # 获取每个数据点所属的簇中心和到簇中心的距离
        closest_cluster, distances = pairwise_distances_argmin_min(gps_inputs_reshaped.detach().cpu().numpy(),
                                                                   self.kmeans.cluster_centers_)
        
        # 计算是否为异常（根据到簇中心的距离）
        anomaly_labels = (distances > self.anomaly_threshold).astype(float)  # 0：正常，1：异常
        
        gps_feature = torch.tensor(closest_cluster, dtype=torch.float32).to(gps_inputs.device)  # 簇标签作为特征
        gps_label = torch.tensor(anomaly_labels, dtype=torch.float32).to(gps_inputs.device)  # 0或1作为标签

        # DBSCAN
        # # gps_inputs: shape (batch_size, num_features, seq_len)
        # # 由于 DBSCAN 处理的是二维数据，所以我们要将输入数据展平为二维
        # batch_size, num_features, seq_len = gps_inputs.shape
        # gps_inputs_reshaped = gps_inputs.view(batch_size,
        #                                       -1).detach().cpu().numpy()  # (batch_size, num_features * seq_len)
        
        # # 训练 DBSCAN 模型并预测簇标签
        # dbscan_labels = self.dbscan.fit_predict(gps_inputs_reshaped)
        
        # # 判断哪些点是噪声点（即没有被分配到任何簇的点，标签为 -1）
        # anomaly_labels = (dbscan_labels == -1).astype(float)  # -1 表示噪声点，1表示异常
        
        # # 将簇标签作为特征，异常标签作为模型输出
        # gps_feature = torch.tensor(dbscan_labels, dtype=torch.float32).to(gps_inputs.device)  # 簇标签作为特征
        # gps_label = torch.tensor(anomaly_labels, dtype=torch.float32).to(gps_inputs.device)  # 0或1作为标签

        return gps_feature, gps_label


    # def forward(self, gps_inputs=None, img_single_inputs=None, img_pair_inputs=None, model_type="all"):
    #     if model_type == "gps":
    #         return self.forward_gps(gps_inputs)
    #     else:
    #         raise ValueError("Mode should be one of 'gps', 'image', or 'anomaly_detection'.")
    # def forward(self, gps_inputs=None, img_single_inputs=None, img_pair_inputs=None, model_type="all"):
    #     if model_type == "kmeans":
    #         return self.forward_gps(gps_inputs)
    #     else:
    #         raise ValueError("Mode should be one of 'gps', 'image', or 'anomaly_detection'.")

    def forward(self, gps_inputs=None, img_single_inputs=None, img_pair_inputs=None, model_type="all"):
        if model_type == "kmeans":
            return self.forward_gps(gps_inputs)
        else:
            raise ValueError("Mode should be one of 'gps', 'image', or 'anomaly_detection'.")


