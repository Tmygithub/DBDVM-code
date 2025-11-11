import torch
import argparse
import numpy as np
from models.fusion_for_gps_img import FusionForImageGps
from models.fusion_for_img_pre import FusionForImagePre
from models.fusion_for_LR import FusionForImageLR
from models.muti_model import MultiModalModel
from models.only_one_model import OnlyOneModel
from modules import metrics
from modules.datasets import load_combined_data
from modules.metrics import metrics_gps, metrics_img
from modules.optimizers import build_optimizer, build_lr_scheduler
from modules.tester import Tester
from modules.trainer import Trainer, train_model
from modules.loss import get_criterion
import warnings
from sklearn.exceptions import UndefinedMetricWarning

warnings.simplefilter(action='ignore', category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", category=UserWarning, module='torchvision')

def parse_args():
    # Data loader settings
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv_file', type=str, default='/home/tmy/mutimodel/model/gps_csv/3756_with_labels.csv',help='Path to the CSV file.')
    parser.add_argument('--val_size', type=float, default=0.15, help='Validation data split ratio.')
    parser.add_argument('--test_size', type=float, default=0.15, help='Test data split ratio.')
    parser.add_argument('--gps_noise_std', type=float, default=0.1, help='Standard deviation for GPS noise.')

    # Model settings (for gps_model)
    parser.add_argument('--input_channels', type=int, default=1, help='Input dimension for GPS model')
    parser.add_argument('--conv1_out_channels', type=int, default=32, help='Number of output channels for conv1')
    parser.add_argument('--conv2_out_channels', type=int, default=64, help='Number of output channels for conv2')
    parser.add_argument('--kernel_size', type=int, default=3, help='Kernel size for conv layers')
    parser.add_argument('--padding', type=int, default=1, help='Padding for conv layers')
    parser.add_argument('--pool_kernel_size', type=int, default=2, help='Kernel size for max pooling layers')
    parser.add_argument('--fc1_output_dim', type=int, default=128,
                        help='Output dimension for the first fully connected layer')
    parser.add_argument('--dropout_rate', type=float, default=0.5, help='Dropout rate')

    # Model settings (for image_model)
    parser.add_argument('--visual_extractor', type=str, default='resnet101',
                        help='The visual extractor to be used (e.g., resnet50, resnet101)')
    parser.add_argument('--visual_extractor_02', type=str, default='ViT',
                        help='The second visual extractor to be used (e.g., ViT)')
    # parser.add_argument('--visual_extractor', type=str,default='resnet101',
    #                     choices=['vgg16', 'alexnet', 'googlenet', 'densenet121', 'resnet50', 'resnet101'],
    #                     help='The visual extractor to be used (e.g., vgg16, alexnet, googlenet, densenet121, resnet50, resnet101)')
    # parser.add_argument('--visual_extractor_02', type=str, default='ViT', choices=['ViT', 'PiT', 'mamba'],
    #                     help='The second visual extractor to be used (e.g., ViT, PiT, mamba)')

    parser.add_argument('--visual_extractor_pretrained', type=bool, default=True,help='Use pretrained weights for the visual extractor')
    parser.add_argument('--visual_extractor_02_image_size', type=int, default=224, help='Image size for ViT')
    parser.add_argument('--visual_extractor_02_patch_size', type=int, default=16, help='Patch size for ViT')
    parser.add_argument('--visual_extractor_02_num_classes', type=int, default=3, help='Number of classes for ViT')
    parser.add_argument('--visual_extractor_02_dim', type=int, default=768, help='Dimension of ViT model')
    parser.add_argument('--visual_extractor_02_depth', type=int, default=12,
                        help='Depth of ViT model (number of transformer layers)')
    parser.add_argument('--visual_extractor_02_heads', type=int, default=12,
                        help='Number of attention heads in ViT model')
    parser.add_argument('--visual_extractor_02_dropout', type=float, default=0.1, help='Dropout rate in ViT model')
    parser.add_argument('--visual_extractor_02_mlp_dim', type=int, default=1024,
                        help='Dimension of the MLP in ViT model')
    parser.add_argument('--visual_extractor_02_emd_dropout', type=float, default=0.1,
                        help='Embedding dropout in ViT model')
    parser.add_argument('--fusion_dim', type=int, default=128, help='Dimension of the feature fusion layer')
    parser.add_argument('--num_classes', type=int, default=3, help='Number of output classes')

    # Model settings (for anomaly_model)
    parser.add_argument('--gps_feature_dim', type=int, default=128, help='Dimension of GPS feature vector')
    parser.add_argument('--image_feature_dim', type=int, default=128, help='Dimension of Image feature vector')
    parser.add_argument('--attention_dim', type=int, default=512, help='Dimension of Attention layer')
    parser.add_argument('--attention_heads', type=int, default=8, help='Number of Attention heads')
    parser.add_argument('--attention_head_dim', type=int, default=64, help='Dimension of each Attention head')

    # loss
    parser.add_argument('--alpha', type=float, default=0.25, help='Alpha value for Focal Loss')
    parser.add_argument('--gamma', type=float, default=2.0, help='Gamma value for Focal Loss')
    parser.add_argument('--model_type', type=str, choices=['image', 'anomaly', 'gps'], default='anomaly',help='Type of model')
    parser.add_argument('--weights', type=list, default=None, help='Weights for the loss function')

    # Optimization
    parser.add_argument('--optim', type=str, default='AdamW', help='the type of the optimizer.')
    parser.add_argument('--weight_decay', type=float, default=5e-5, help='the weight decay.')
    parser.add_argument('--amsgrad', type=bool, default=True, help='whether to use AMSGrad in the optimizer.')
    parser.add_argument('--mode', type=str, default='min', help='mode for ReduceLROnPlateau scheduler.')
    parser.add_argument('--factor', type=float, default=0.1, help='factor for ReduceLROnPlateau scheduler.')
    parser.add_argument('--patience', type=int, default=10, help='patience for ReduceLROnPlateau scheduler.')
    parser.add_argument('--verbose', type=bool, default=True, help='whether to print the training process.')
    parser.add_argument('--lr_scheduler', type=str, default='ReduceLROnPlateau', help='the type of the learning rate scheduler.')
    parser.add_argument('--step_size', type=int, default=50, help='the step size of the learning rate scheduler.')
    parser.add_argument('--optimizer_img', type=str, default='AdamW', help='Optimizer for image model')
    parser.add_argument('--optimizer', type=str, default='AdamW', help='Optimizer for anomaly detection model')
    parser.add_argument('--optimizer_gps', type=str, default='AdamW', help='Optimizer for GPS model')

    # Model metrics calculation parameters
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers for data loading')
    parser.add_argument('--device', type=str, default='cuda', choices=['cpu', 'cuda'],
                        help='Device to use for computation')
    parser.add_argument('--model', type=str, choices=['image_model', 'anomaly_model', 'gps_model'],default='anomaly_model', help='Type of model')
    parser.add_argument('--data_loader', type=str, choices=['train_dataloader', 'val_dataloader', 'test_dataloader'],default='test_dataloader',help='Type of dataloader')


    # Trainer settings
    parser.add_argument('--n_gpu', type=int, default=1, help='Number of GPUs to use.')
    parser.add_argument('--save_period', type=int, default=10, help='Save model every save_period epochs.')
    parser.add_argument('--monitor_mode', type=str, default='min', help='Metric mode: min or max.')
    parser.add_argument('--monitor_metric', type=str, default='loss', help='Metric to monitor (e.g., loss, accuracy).')
    parser.add_argument('--early_stop', type=int, default=5, help='Early stop after N epochs without improvement.')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Directory to save checkpoints.')
    parser.add_argument('--resume', type=str, default=None, help='Path to resume checkpoint.')
    parser.add_argument('--record_dir', type=str, default='./records', help='Directory to save training records.')
    parser.add_argument('--dataset_name', type=str, default='dataset', help='Name of the dataset.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed.')
    parser.add_argument('--d_model', type=int, default=512, help='The dimension of the Transformer.')

    # often
    parser.add_argument('--lr_gps', type=float, default=5e-5, help='the learning rate for the GPS model.')
    parser.add_argument('--lr_img', type=float, default=5e-5, help='the learning rate for the image model.')
    parser.add_argument('--lr_anomaly', type=float, default=5e-5, help='the learning rate for the anomaly model.')
    parser.add_argument('--batch_size', type=int, default=32, help='Number of samples per batch.')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs to train.')

    args = parser.parse_args()
    return args


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # parse arguments
    args = parse_args()

    # fix random seeds
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(args.seed)


    # create data loader
    train_dataloader, val_dataloader, test_dataloader = load_combined_data(args)

    # build model architecture
    # gps_model = GPSModel(args).to(device)
    # image_model = ImageModel(args).to(device)
    # anomaly_model = AnomalyDetectionModel(gps_model, image_model,args).to(device)
    model = MultiModalModel(args).to(device)

    criterion_gps = get_criterion(args, "gps")
    criterion_img = get_criterion(args, "image")
    criterion = get_criterion(args, "anomaly")

    # build optimizer, learning rate scheduler
    optimizer_gps = build_optimizer(args, model, 'gps')
    optimizer_img = build_optimizer(args, model, 'image')
    optimizer = build_optimizer(args, model, 'anomaly')
    lr_scheduler = build_lr_scheduler(args, optimizer)


    print("Start GPS ploting")
    tester_gps = Tester(model,'gps',criterion_gps,criterion_img,criterion, metrics_gps,metrics_img,metrics, optimizer_gps,optimizer_img,optimizer, lr_scheduler, train_dataloader, val_dataloader,
                 test_dataloader,args)
    tester_gps.plot()
    print("Finish GPS ploting")
    print("Start Image ploting")
    tester_img = Tester(model,'image',criterion_gps,criterion_img,criterion, metrics_gps,metrics_img,metrics, optimizer_gps,optimizer_img,optimizer, lr_scheduler, train_dataloader, val_dataloader,
                 test_dataloader,args)
    tester_img.plot()
    print("Finish Image ploting")
    print("Start Anomaly ploting")
    tester_anomaly = Tester(model,'anomaly',criterion_gps,criterion_img,criterion, metrics_gps,metrics_img,metrics, optimizer_gps,optimizer_img,optimizer, lr_scheduler, train_dataloader, val_dataloader,
                 test_dataloader,args)
    tester_anomaly.plot()
    print("Finish Anomaly ploting")


if __name__ == '__main__':
    main()
