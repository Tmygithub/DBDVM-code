# import pandas as pd
# import numpy as np
# import torch
# from torch.utils.data import DataLoader, Dataset
# from torchvision import transforms
# from PIL import Image
# from sklearn.preprocessing import StandardScaler
# from modules.dataloaders import balance_and_split_data
# class CombinedDataset(Dataset):
#     def __init__(self, csv_file,  gps_noise_std,val_size , test_size,batch_size):
#         self.csv_file = csv_file
#         self.val_size = val_size
#         self.test_size = test_size
#         self.batch_size = batch_size
#         self.data = pd.read_csv(csv_file)
#         self.gps_noise_std = gps_noise_std
#         # Extract GPS features and labels
#         self.X_gps = self.data[['east_coord', 'north_coord', 'angle', 'speed', 'acceleration']].values
#         self.y_gps = self.data['gps_label'].values
#         self.image_L_paths = self.data['image_L'].values
#         self.image_R_paths = self.data['image_R'].values
#         self.image_label_L = self.data['image_label_L'].values
#         self.image_label_R = self.data['image_label_R'].values
#         self.anomaly_labels = self.data['label'].values
#         # Add noise to GPS data
#         noise = np.random.normal(0, self.gps_noise_std, self.X_gps.shape)
#         self.X_gps += noise
#         # Standardize GPS data
#         self.scaler = StandardScaler()
#         self.X_gps_scaled = self.scaler.fit_transform(self.X_gps)
#
#     def __len__(self):
#         return len(self.data)
#
#     def __getitem__(self, idx):
#         gps_data = torch.tensor(self.X_gps_scaled[idx], dtype=torch.float32).unsqueeze(0)
#         gps_label = torch.tensor(self.y_gps[idx], dtype=torch.float32)
#         anomaly_label = torch.tensor(self.anomaly_labels[idx], dtype=torch.float32)
#
#         # Load and transform images
#         img_L = Image.open(self.image_L_paths[idx]).convert('RGB')
#         img_R = Image.open(self.image_R_paths[idx]).convert('RGB')
#         image_transform = transforms.Compose([
#             transforms.Resize((224, 224)),
#             transforms.RandomResizedCrop(224),
#             transforms.RandomRotation(15),
#             transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
#             transforms.ToTensor(),
#             transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
#         ])
#         if image_transform:
#             img_L = image_transform(img_L)
#             img_R = image_transform(img_R)
#
#         img_label_L = torch.tensor(self.image_label_L[idx], dtype=torch.float32)
#         img_label_R = torch.tensor(self.image_label_R[idx], dtype=torch.float32)
#
#         return gps_data, gps_label, img_L, img_R, img_label_L, img_label_R, anomaly_label
#
#
# def load_combined_data(args):
#
#     dataset = CombinedDataset(
#         csv_file=args.csv_file,
#         gps_noise_std=args.gps_noise_std,
#         val_size=args.val_size,
#         test_size=args.test_size,
#         batch_size=args.batch_size
#     )
#
#     # 继续处理数据集
#     train_indices, val_indices, test_indices = balance_and_split_data(dataset, args.val_size, args.test_size)
#     train_dataset = torch.utils.data.Subset(dataset, train_indices)
#     val_dataset = torch.utils.data.Subset(dataset, val_indices)
#     test_dataset = torch.utils.data.Subset(dataset, test_indices)
#
#     train_dataloader = DataLoader(train_dataset, args.batch_size, shuffle=True)
#     val_dataloader = DataLoader(val_dataset, args.batch_size, shuffle=False)
#     test_dataloader = DataLoader(test_dataset, args.batch_size, shuffle=False)
#
#     return train_dataloader, val_dataloader, test_dataloader
#
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from PIL import Image
from sklearn.preprocessing import StandardScaler
from modules.dataloaders import balance_and_split_data
from sentence_transformers import SentenceTransformer  # 加载本地模型

class CombinedDataset(Dataset):
    def __init__(self, csv_file, gps_noise_std, seq_len):
        self.csv_file = csv_file
        self.gps_noise_std = gps_noise_std
        self.data = pd.read_csv(csv_file)
        self.seq_len = seq_len
        self.timestamps = self.data['timestamp'].values

        # ====== 1. 读取原始数据 ======
        self.X_gps = self.data[['east_coord', 'north_coord', 'angle', 'speed', 'acceleration']].values
        self.y_gps = self.data['label'].values
        self.image_L_paths = self.data['image_L'].values
        self.image_R_paths = self.data['image_R'].values
        self.image_label_L = self.data['image_label_L'].values
        self.image_label_R = self.data['image_label_R'].values
        self.anomaly_labels = self.data['label'].values
        self.log_labels = self.data['log_label'].values  # 读取日志标签
        
        # ====== 2. 处理 GPS 特征 ======
        weights = np.array([2, 2, 4, 1, 1])
        self.X_gps = self.X_gps * weights
        noise = np.random.normal(0, self.gps_noise_std, self.X_gps.shape)
        self.X_gps += noise
        self.scaler = StandardScaler()
        self.X_gps_scaled = self.scaler.fit_transform(self.X_gps)

        # ====== 3. 加载日志模板并提取 BERT 向量 ======
        self.log_text = self.data['parsed_template'].fillna("").astype(str).tolist()
        bert_model_path = "/home/liuyanyi/code/yy/MMAD/all-MiniLM-L6-v2"
        self.bert_model = SentenceTransformer(bert_model_path)
        self.log_features = self.bert_model.encode(self.log_text, show_progress_bar=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        gps_data = torch.tensor(self.X_gps_scaled[idx], dtype=torch.float32).unsqueeze(0)
        gps_label = torch.tensor(self.y_gps[idx], dtype=torch.float32)
        anomaly_label = torch.tensor(self.anomaly_labels[idx], dtype=torch.float32)

        # 图像读取
        img_L = Image.open(self.image_L_paths[idx]).convert('RGB')
        img_R = Image.open(self.image_R_paths[idx]).convert('RGB')
        image_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomResizedCrop(224),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        img_L = image_transform(img_L)
        img_R = image_transform(img_R)

        img_label_L = torch.tensor(self.image_label_L[idx], dtype=torch.float32)
        img_label_R = torch.tensor(self.image_label_R[idx], dtype=torch.float32)

        # 日志向量和标签
        log_feature = torch.tensor(self.log_features[idx], dtype=torch.float32)
        log_label = torch.tensor(self.log_labels[idx], dtype=torch.long)  # 使用long类型匹配CrossEntropyLoss需求

        return gps_data, gps_label, img_L, img_R, img_label_L, img_label_R, anomaly_label, log_feature, log_label


def load_combined_data(args):
    dataset = CombinedDataset(
        csv_file=args.csv_file,
        gps_noise_std=args.gps_noise_std,
        seq_len=args.seq_len
    )

    train_indices, val_indices, test_indices = balance_and_split_data(dataset, args.val_size, args.test_size)
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)

    train_dataloader = DataLoader(train_dataset, args.batch_size, shuffle=True, drop_last=True,pin_memory=True,num_workers=args.num_workers)
    val_dataloader = DataLoader(val_dataset, args.batch_size, shuffle=False, drop_last=True, pin_memory=True,num_workers=args.num_workers)
    test_dataloader = DataLoader(test_dataset, args.batch_size, shuffle=False, drop_last=True, pin_memory=True,num_workers=args.num_workers)

    return train_dataloader, val_dataloader, test_dataloader
def load_combined_data1(args):
    # Load the dataset without splitting
    dataset = CombinedDataset(
        csv_file=args.csv_file,
        gps_noise_std=args.gps_noise_std,
        seq_len=args.seq_len
    )

    # Create a DataLoader with batch_size=1 to load a single data point
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, drop_last=False, pin_memory=True, num_workers=args.num_workers)

    return dataloader
