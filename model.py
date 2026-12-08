import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50

TIMM_MODELS = {
    'dinov2': 'vit_base_patch14_reg4_dinov2.lvd142m',
    'clip': 'vit_base_patch16_clip_224.openai',
}


class ConvNeuralNet(nn.Module):
    """The network from classifier.py, up to fc1. Its fc2 and dropout are now in SidewalkTagger.
    Eight poolings take a 256x256 input down to 1x1, so it only accepts that size."""

    def __init__(self):
        super(ConvNeuralNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)

        self.conv5 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(512)

        self.conv6 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(512)

        self.conv7 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn7 = nn.BatchNorm2d(512)

        self.conv8 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn8 = nn.BatchNorm2d(512)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(512 * 1 * 1, 1024)
        self.fc1_bn = nn.BatchNorm1d(1024)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        x = self.pool(F.relu(self.bn5(self.conv5(x))))
        x = self.pool(F.relu(self.bn6(self.conv6(x))))
        x = self.pool(F.relu(self.bn7(self.conv7(x))))
        x = self.pool(F.relu(self.bn8(self.conv8(x))))

        x = x.view(x.size(0), -1)
        return F.relu(self.fc1_bn(self.fc1(x)))


def build_backbone(name, image_size, pretrained, feature_dim=None):
    """Returns the backbone with its classifier removed, plus its feature size.
    name='none' takes cached features as input (train_head.py), so feature_dim must be given."""
    if name == 'none':
        return nn.Identity(), feature_dim
    if name == 'cnn':
        return ConvNeuralNet(), 1024
    if name == 'resnet50':
        net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        num_features = net.fc.in_features
        net.fc = nn.Identity()
        return net, num_features
    net = timm.create_model(TIMM_MODELS[name], pretrained=pretrained, num_classes=0, img_size=image_size)
    return net, net.num_features


HEADS = ['bias', 'shared', 'separate']


class SidewalkTagger(nn.Module):
    """Shared backbone with one sigmoid output per tag. Outputs logits; masking happens in the loss and at inference.

    head='shared':   one output per tag name, used by every category.
    head='bias':     shared outputs plus a learned bias per (category, tag), so a shared tag like narrow
                     can have a different base rate for curb ramps (9%) and obstacles (60%).
    head='separate': a separate output per (category, tag); categories share only the backbone.
    """

    def __init__(self, backbone, num_tags, image_size=224, pretrained=True, head='bias', num_categories=4,
                 feature_dim=None):
        super(SidewalkTagger, self).__init__()
        self.backbone, num_features = build_backbone(backbone, image_size, pretrained, feature_dim)
        self.dropout = nn.Dropout(0.25)
        self.head_type = head
        self.num_categories = num_categories
        self.head = nn.Linear(num_features, num_tags * num_categories if head == 'separate' else num_tags)
        if head == 'bias':
            self.category_bias = nn.Parameter(torch.zeros(num_categories, num_tags))

    def forward(self, x, categories):
        logits = self.head(self.dropout(self.backbone(x)))
        if self.head_type == 'separate':
            logits = logits.view(len(x), self.num_categories, -1)[torch.arange(len(x), device=x.device), categories]
        elif self.head_type == 'bias':
            logits = logits + self.category_bias[categories]
        return logits

    def init_category_bias(self, prevalence):
        """Start each (category, tag) at the log-odds of its training rate instead of 0.5."""
        log_odds = torch.logit(torch.as_tensor(prevalence, dtype=torch.float32).clamp(1e-3, 1 - 1e-3))
        with torch.no_grad():
            if self.head_type == 'bias':
                self.category_bias.copy_(log_odds)
                self.head.bias.zero_()
            elif self.head_type == 'separate':
                self.head.bias.copy_(log_odds.flatten())

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False


def head_param_groups(model, lr, weight_decay):
    """Weight decay applies to the head's weight matrix only. Decaying the biases would pull every tag's base
    rate toward 50%, which hurts rare tags most."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if name.startswith('backbone.') or not param.requires_grad:
            continue
        (decay if name == 'head.weight' else no_decay).append(param)
    return [{'params': decay, 'lr': lr, 'weight_decay': weight_decay},
            {'params': no_decay, 'lr': lr, 'weight_decay': 0.0}]


def gradcam_layer(model):
    """The layer whose activations Grad-CAM weights: a late convolutional stage, or the last transformer block."""
    backbone = model.backbone
    if isinstance(backbone, ConvNeuralNet):
        return backbone.conv5  # 16x16 at a 256 input; later layers are down to 2x2, too coarse to show anything
    if hasattr(backbone, 'layer4'):
        return backbone.layer4
    if hasattr(backbone, 'blocks'):
        return backbone.blocks[-1]
    raise ValueError('No Grad-CAM layer for this backbone')


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device)
    model = SidewalkTagger(checkpoint['backbone'], len(checkpoint['tags']), checkpoint['image_size'], pretrained=False,
                           head=checkpoint.get('head', 'shared'))  # checkpoints from before heads existed are shared
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device).eval()
    return model, checkpoint
