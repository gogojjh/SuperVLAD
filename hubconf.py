dependencies = ['torch']

import torch
from model import network
import util
import argparse

def trained_model(backbone='dino'):
    args = argparse.Namespace()
    args.foundation_model_path = None
    args.backbone = backbone
    args.supervlad_clusters = 4
    args.ghost_clusters = 1
    args.crossimage_encoder = True
    args.fc_output_dim = None
    args.freeze_te = None
    args.device = 'cpu'

    # args.resume = 'https://github.com/gogojjh/SuperVLAD/releases/download/v1.0.0/SuperVLAD.pth'
    args.resume = '/Rocket_ssd/image_matching_model_weights/SuperVLAD.pth'

    # Set features_dim based on backbone type as defined in network.py
    if backbone.startswith('cct'):
        args.features_dim = 384
    elif backbone.startswith('vit') or backbone.startswith('dino'):
        args.features_dim = 768
    else:
        args.features_dim = 1024  # Default for resnet and other architectures
    
    # Load model
    model = network.SuperVLADModel(args)
    if args.resume is not None:
        model = util.resume_model(args, model)
    model = torch.nn.DataParallel(model)
    
    return model

if __name__ == "__main__":
    model = trained_model("dino")
    print(model)