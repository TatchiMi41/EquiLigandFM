import torch
import torch.nn as nn
import torch.nn.functional as F

class FlowMatchingLoss(nn.Module):
    def __init__(self, cat_weight=1.0):
        super().__init__()
        self.cat_weight = cat_weight
        self.mse_loss = nn.MSELoss(reduction='mean')
        self.ce_loss = nn.CrossEntropyLoss(reduction='mean')

    def forward(self, pos_pred, pos_true, logits_pred, type_true_idx):
        loss_pos = self.mse_loss(pos_pred, pos_true)
        loss_cat = self.ce_loss(logits_pred, type_true_idx)

        loss_total = loss_pos + self.cat_weight * loss_cat

        return loss_total, {
            "loss_total": loss_total.item(),
            "loss_pos": loss_pos.item(),
            "loss_cat": loss_cat.item()
        }