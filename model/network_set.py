import os
import torch
import logging
import torchvision
from torch import nn
from os.path import join
from transformers import ViTModel, DeiTModel
# from google_drive_downloader import GoogleDriveDownloader as gdd

from model.cct import cct_14_7x2_384
from model.normalization import L2Norm
import model.supervlad_layer as supervlad_layer

from torch.nn import Module, Linear, Dropout, LayerNorm, Identity
import torch.nn.functional as F
import math
from model.vision_transformer import vit_small, vit_base, vit_large, vit_giant2

# Pretrained models on Google Landmarks v2 and Places 365
PRETRAINED_MODELS = {
    'resnet18_places'  : '1DnEQXhmPxtBUrRc81nAvT8z17bk-GBj5',
    'resnet50_places'  : '1zsY4mN4jJ-AsmV3h4hjbT72CBfJsgSGC',
    'resnet101_places' : '1E1ibXQcg7qkmmmyYgmwMTh7Xf1cDNQXa',
    'vgg16_places'     : '1UWl1uz6rZ6Nqmp1K5z3GHAIZJmDh4bDu',
    'resnet18_gldv2'   : '1wkUeUXFXuPHuEvGTXVpuP5BMB-JJ1xke',
    'resnet50_gldv2'   : '1UDUv6mszlXNC1lv6McLdeBNMq9-kaA70',
    'resnet101_gldv2'  : '1apiRxMJpDlV0XmKlC5Na_Drg2jtGL-uE',
    'vgg16_gldv2'      : '10Ov9JdO7gbyz6mB5x0v_VSAUMj91Ta4o'
}

class GeMPooling(nn.Module):
    """
    Generalized Mean (GeM) Pooling layer with learnable parameter.
    
    GeM pooling is defined as: (1/|S| * sum(x^p))^(1/p)
    where p is a learnable parameter.
    """
    def __init__(self, p_init=1.0, eps=1e-6):
        super(GeMPooling, self).__init__()
        self.p = nn.Parameter(torch.ones(1) * p_init)
        self.eps = eps
    
    def forward(self, x, dim=1):
        """
        Args:
            x: Input tensor of shape (B, S, D) where B=batch, S=set_size, D=feature_dim
            dim: Dimension along which to pool (default: 1 for set dimension)
        Returns:
            Pooled tensor of shape (B, D)
        """
        # Clamp p to avoid numerical instability
        p = torch.clamp(self.p, min=self.eps, max=10.0)
        
        # Compute GeM pooling: (1/|S| * sum(x^p))^(1/p)
        # For numerical stability, we use log-sum-exp trick
        x_p = torch.pow(torch.abs(x) + self.eps, p)
        x_p_sum = torch.sum(x_p, dim=dim, keepdim=True)
        x_gem = torch.pow(x_p_sum / x.shape[dim], 1.0 / p)
        
        # Preserve sign
        x_gem = x_gem * torch.sign(x).sum(dim=dim, keepdim=True)
        
        return x_gem.squeeze(dim)

class SuperVLADModel(nn.Module):
    """
    The SuperVLAD network adapted for Set Input.
    It processes a set of unordered images (Batch x Set_Size x C x H x W)
    and outputs a single, set-level descriptor (Batch x D).
    """
    def __init__(self, args, pretrained_foundation=False, foundation_model_path=None):
        super().__init__()
        self.backbone = get_backbone(args, pretrained_foundation, foundation_model_path)
        self.arch_name = args.backbone
        # crossimage_encoder: False: 
        # Set descriptors do not require a cross-image encoder because the images are unordered
        self.crossimage_encoder = False 
        self.aggregation = supervlad_layer.SuperVLAD(clusters_num=args.supervlad_clusters, ghost_clusters_num=args.ghost_clusters, dim=args.features_dim,
                                work_with_tokens=args.work_with_tokens)

        if self.crossimage_encoder:
            encoder_layer = nn.TransformerEncoderLayer(d_model=768, nhead=16, dim_feedforward=2048, activation="gelu", dropout=0.1, batch_first=False)
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)  # Cross-image encoder

        if args.fc_output_dim != None:
            # Concatenate fully connected layer to the aggregation layer
            self.aggregation = nn.Sequential(self.aggregation,
                                             nn.Linear(args.features_dim, args.fc_output_dim),
                                             L2Norm())
            args.features_dim = args.fc_output_dim
        
        self.pooling = GeMPooling()

    def forward(self, x, queryflag=0):
        B, S, C, H, W = x.shape # (Batch_Size, Set_Size, C, H, W)
        x = x.view(B * S, C, H, W)
        x = self.backbone(x) # (B*S, C, H, W) -> (B*S, N_patch*N_patch, D)

        if self.arch_name.startswith("vit"):
            _, P, D = x.last_hidden_state.shape
            W = H = int(math.sqrt(P-1))
            x1 = x.last_hidden_state[:, 1:, :].view(B*S, W, H, D).permute(0, 3, 1, 2) 
            x_desc = self.aggregation(x1)
        elif self.arch_name.startswith("cct"):
            _, P, D = x.shape
            H = W = int(math.sqrt(P))
            x = x.view(B*S, W, H, D).permute(0, 3, 1, 2) 
            x_desc = self.aggregation(x)
        elif self.arch_name.startswith("dino"):
            _, P, D = x["x_prenorm"].shape
            W = H = int(math.sqrt(P-1))
            x0 = x["x_norm_clstoken"]
            x_set_tokens = x["x_norm_patchtokens"].view(B*S, H, W, D)
            x_merge_tokens = x_set_tokens.view(B, S, H, W, D).reshape(B, S*H, W, D)
            x1 = x_merge_tokens.permute(0, 3, 1, 2) # (B, S*H, W, D) -> (B, D, S*H, W)
            x_desc = self.aggregation(x1) # (B, D, S*H, W) -> (B*S, clusters_num * D)
        else:
            x_desc = self.aggregation(x)
        
        if self.crossimage_encoder:
            x_desc = self.encoder(x_desc.view(B, -1, D)).view(B, -1)
        
        ##### Option 1: GeM Pooling
        # x_set = x_desc.view(B, S, -1)
        # x_final = self.pooling(x_set, dim=1)
        # x_final = torch.nn.functional.normalize(x_final, p=2, dim=-1)
        ##### Option 2: Use the last token (baseline)
        # x_set = x_desc.view(B, S, -1)
        # x_final = x_set[:, -1, :].view(B, -1)
        # x_final = torch.nn.functional.normalize(x_final, p=2, dim=-1)

        x_final = torch.nn.functional.normalize(x_desc, p=2, dim=-1)
        return x_final # (B, clusters_num * D)

def get_pretrained_model(args):
    if args.pretrain == 'places':  num_classes = 365
    elif args.pretrain == 'gldv2':  num_classes = 512
    
    if args.backbone.startswith("resnet18"):
        model = torchvision.models.resnet18(num_classes=num_classes)
    elif args.backbone.startswith("resnet50"):
        model = torchvision.models.resnet50(num_classes=num_classes)
    elif args.backbone.startswith("resnet101"):
        model = torchvision.models.resnet101(num_classes=num_classes)
    elif args.backbone.startswith("vgg16"):
        model = torchvision.models.vgg16(num_classes=num_classes)
    
    if args.backbone.startswith('resnet'):
        model_name = args.backbone.split('conv')[0] + "_" + args.pretrain
    else:
        model_name = args.backbone + "_" + args.pretrain
    file_path = join("data", "pretrained_nets", model_name +".pth")
    
    if not os.path.exists(file_path):
        gdd.download_file_from_google_drive(file_id=PRETRAINED_MODELS[model_name],
                                            dest_path=file_path)
    state_dict = torch.load(file_path, map_location=torch.device('cpu'))
    model.load_state_dict(state_dict)
    return model

def get_backbone(args, pretrained_foundation, foundation_model_path):
    # The aggregation layer works differently based on the type of architecture
    args.work_with_tokens = False
    if args.backbone.startswith("resnet"):
        if args.pretrain in ['places', 'gldv2']:
            backbone = get_pretrained_model(args)
        elif args.backbone.startswith("resnet18"):
            backbone = torchvision.models.resnet18(pretrained=True)
        elif args.backbone.startswith("resnet50"):
            backbone = torchvision.models.resnet50(pretrained=True)
        elif args.backbone.startswith("resnet101"):
            backbone = torchvision.models.resnet101(pretrained=True)
        for name, child in backbone.named_children():
            # Freeze layers before conv_3
            if name == "layer3":
                break
            for params in child.parameters():
                params.requires_grad = False
        if args.backbone.endswith("conv4"):
            logging.debug(f"Train only conv4_x of the resnet{args.backbone.split('conv')[0]} (remove conv5_x), freeze the previous ones")
            layers = list(backbone.children())[:-3]
        elif args.backbone.endswith("conv5"):
            logging.debug(f"Train only conv4_x and conv5_x of the resnet{args.backbone.split('conv')[0]}, freeze the previous ones")
            layers = list(backbone.children())[:-2]
    elif args.backbone == "vgg16":
        if args.pretrain in ['places', 'gldv2']:
            backbone = get_pretrained_model(args)
        else:
            backbone = torchvision.models.vgg16(pretrained=True)
        layers = list(backbone.features.children())[:-2]
        for l in layers[:-5]:
            for p in l.parameters(): p.requires_grad = False
        logging.debug("Train last layers of the vgg16, freeze the previous ones")
    elif args.backbone == "alexnet":
        backbone = torchvision.models.alexnet(pretrained=True)
        layers = list(backbone.features.children())[:-2]
        for l in layers[:5]:
            for p in l.parameters(): p.requires_grad = False
        logging.debug("Train last layers of the alexnet, freeze the previous ones")
    elif args.backbone.startswith("cct"):
        if args.backbone.startswith("cct384"):
            backbone = cct_14_7x2_384(pretrained=True, progress=True, aggregation=args.aggregation)
        if args.trunc_te:
            logging.debug(f"Truncate CCT at transformers encoder {args.trunc_te}")
            backbone.classifier.blocks = torch.nn.ModuleList(backbone.classifier.blocks[:args.trunc_te].children())
        if args.freeze_te:
            logging.debug(f"Freeze all the layers up to tranformer encoder {args.freeze_te}")
            for p in backbone.parameters():
                p.requires_grad = False
            for name, child in backbone.classifier.blocks.named_children():
                if int(name) > args.freeze_te:
                    for params in child.parameters():
                        params.requires_grad = True
        args.features_dim = 384
        return backbone
    elif args.backbone.startswith("vit"):
        backbone = ViTModel.from_pretrained('google/vit-base-patch16-224-in21k')
        # if args.resize[0] == 224:
        #     backbone = ViTModel.from_pretrained('google/vit-base-patch16-224-in21k')
        # elif args.resize[0] == 384:
        #     backbone = ViTModel.from_pretrained('google/vit-base-patch16-384')
        # else:
        #     raise ValueError('Image size for ViT must be either 224 or 384')

        if args.trunc_te:
            logging.debug(f"Truncate ViT at transformers encoder {args.trunc_te}")
            backbone.encoder.layer = backbone.encoder.layer[:args.trunc_te]
        if args.freeze_te:
            logging.debug(f"Freeze all the layers up to tranformer encoder {args.freeze_te+1}")
            for p in backbone.parameters():
                p.requires_grad = False
            for name, child in backbone.encoder.layer.named_children():
                if int(name) > args.freeze_te:
                    for params in child.parameters():
                        params.requires_grad = True
        args.features_dim = 768
        return backbone

    elif args.backbone.startswith("dino"):
        backbone = vit_base(patch_size=14,img_size=518,init_values=1,block_chunks=0)  
        if pretrained_foundation:
            assert foundation_model_path is not None, "Please specify foundation model path."
            model_dict = backbone.state_dict()
            state_dict = torch.load(foundation_model_path)
            model_dict.update(state_dict.items())
            backbone.load_state_dict(model_dict)

        if args.freeze_te:
            for p in backbone.parameters():
                p.requires_grad = False

            for name, child in backbone.blocks.named_children():
                # Default: freeze the first 8 blocks, fine-tune the last 4 blocks
                if int(name) >= args.freeze_te:
                    for params in child.parameters():
                        params.requires_grad = True

        args.features_dim = 768 #1024
        return backbone
    
    backbone = torch.nn.Sequential(*layers)
    args.features_dim = get_output_channels_dim(backbone)  # Dinamically obtain number of channels in output
    return backbone

def get_output_channels_dim(model):
    """Return the number of channels in the output of a model."""
    return model(torch.ones([1, 3, 224, 224])).shape[1]