import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(loss, masks):
    return (loss * masks).sum() / masks.sum().clamp(min=1)


class MaskedBCELoss(nn.Module):
    """BCE over the tags valid for each image's category. Pass pos_weight for class-weighted BCE."""

    def __init__(self, pos_weight=None):
        super(MaskedBCELoss, self).__init__()
        self.register_buffer('pos_weight', pos_weight)

    def forward(self, logits, labels, masks):
        loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=self.pos_weight, reduction='none')
        return masked_mean(loss, masks)


class MaskedFocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super(MaskedFocalLoss, self).__init__()
        self.gamma = gamma

    def forward(self, logits, labels, masks):
        bce = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
        p_correct = (-bce).exp()
        return masked_mean((1 - p_correct) ** self.gamma * bce, masks)


class MaskedAsymmetricLoss(nn.Module):
    """Asymmetric loss (Ridnik et al., ICCV 2021) for multi-label data with many easy negatives.

    Negatives are down-weighted by p ** gamma_neg, and those the model already puts below `clip` are ignored,
    while positives keep full weight. Aimed at the precision problem: most valid image/tag pairs are negative.
    """

    def __init__(self, gamma_neg=4.0, gamma_pos=0.0, clip=0.05, eps=1e-8):
        super(MaskedAsymmetricLoss, self).__init__()
        self.gamma_neg, self.gamma_pos, self.clip, self.eps = gamma_neg, gamma_pos, clip, eps

    def forward(self, logits, labels, masks):
        probs = torch.sigmoid(logits.float())
        probs_neg = (probs - self.clip).clamp(min=0)
        loss_pos = labels * torch.log(probs.clamp(min=self.eps)) * (1 - probs) ** self.gamma_pos
        loss_neg = (1 - labels) * torch.log((1 - probs_neg).clamp(min=self.eps)) * probs_neg ** self.gamma_neg
        return masked_mean(-(loss_pos + loss_neg), masks)


LOSSES = ['bce', 'weighted_bce', 'focal', 'asl']


def build_criterion(name, pos_weight=None):
    """pos_weight is only used by weighted_bce (see dataset.compute_pos_weight)."""
    if name == 'focal':
        return MaskedFocalLoss()
    if name == 'asl':
        return MaskedAsymmetricLoss()
    return MaskedBCELoss(pos_weight if name == 'weighted_bce' else None)
