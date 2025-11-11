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

class Model(nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        self.device = args.device  # 设备
        self.dropout_rate = args.dropout_rate  # Dropout 率 0.1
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


        self.image_model_02 = ViT(
            image_size=self.visual_extractor_02_image_size,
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

        self.image_concat1 = nn.Sequential(
            nn.Linear(self.visual_extractor_02_mlp_dim * 2, self.visual_extractor_02_mlp_dim),
            nn.LeakyReLU(),
        )

        self.image_concat2 = nn.Sequential(
            nn.Linear(self.visual_extractor_02_dim, self.visual_extractor_02_mlp_dim),
            nn.LeakyReLU(),
        )
        self.image_concat3 = nn.Sequential(
            nn.Linear(self.visual_extractor_02_mlp_dim * 2, self.fusion_dim),
            nn.LeakyReLU(),
        )
        self.image_concat4 = nn.Sequential(
            nn.Linear(self.fusion_dim * 2, self.fusion_dim),
            nn.LeakyReLU(),
        )
        self.image_concat5 = nn.Sequential(
            nn.Linear(self.visual_extractor_02_mlp_dim, self.fusion_dim),
            nn.LeakyReLU(),
        )
        self.image_classifier = nn.Sequential(
            nn.Linear(self.fusion_dim, self.num_classes),
            nn.Softmax(dim=1)
        )

        # # fusion
        self.resnet_norm = nn.BatchNorm2d(self.visual_extractor_02_mlp_dim)
        self.vit_norm = nn.LayerNorm(self.visual_extractor_02_mlp_dim)
        self.activation = nn.ReLU(inplace=True)
        self.attention = Attention(self.fusion_dim * 2)

    def forward(self, images):
        # if images is None:
        #     raise ValueError("Input images are None.")
        # print(f"Input images shape: {images.shape}")
        # print(f"Input images dtype: {images.dtype}")

        # # 测试 image_model 的单独运行
        # try:
        #     local_feats = self.image_model(images)
        #     print(f"Local features shape: {local_feats.shape}")
        # except Exception as e:
        #     print("Error in image_model:", e)
        #     raise
# Input images shape: torch.Size([32, 3, 224, 224])
# Input images dtype: torch.float32
# Local features shape: torch.Size([32, 2048, 7, 7])

        # last_block = self.image_model[-1]  # 最后一个 Sequential 块
        # if isinstance(last_block, nn.Sequential):
        #     last_bottleneck = last_block[-1]  # Sequential 中的最后一个 Bottleneck
        #     if isinstance(last_bottleneck, nn.Module):
        #         target_layers = [last_bottleneck.conv3]  # Bottleneck 的最后一个卷积层
        #     else:
        #         raise ValueError("Last layer in Sequential is not a Bottleneck")
        # else:
        #     raise ValueError("model.image_model[-1] is not a Sequential block")

        # ResNet Features
        local_feats = self.image_model(images)  # (batch_size, 2048, 7, 7)
        local_feats = self.image_avg_fnt(local_feats).squeeze().reshape(images.size(0), -1)  # (batch_size, 2048)
        local_feats = self.image_concat1(local_feats)  # (batch_size, 1024)
        # image_features = self.image_concat5(local_feats)  # (batch_size, 128)
        # # # ViT Features
        cls_feats, _ = self.image_model_02(images)  # cls_feats: (batch_size, 768)
        cls_feats = self.image_concat2(cls_feats)  # (batch_size, 1024)
        # image_features = self.image_concat5(cls_feats)  # (batch_size, 128)
        # resnet_feats = self.resnet_norm(local_feats.unsqueeze(2).unsqueeze(3)).squeeze(3).squeeze(2)  # Normalize
        vit_feats = self.vit_norm(cls_feats)  # Normalize
        fused_feats = torch.cat([local_feats, vit_feats], dim=1)  # Concatenate along feature dimension
        fused_feats = self.activation(fused_feats)  # Apply activation
        image_features = self.image_concat3(fused_feats)
        image_features = self.image_concat5(vit_feats)
        image_labels = self.image_classifier(image_features)  # (batch_size, num_classes)
        return image_labels

