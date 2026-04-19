import timm
import torch

def get_model(device):
    model = timm.create_model(
        'swin_tiny_patch4_window7_224',
        pretrained=True,
        num_classes=5
    )
    return model.to(device)