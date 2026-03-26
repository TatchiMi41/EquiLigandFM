import torch
import torch.nn as nn
import torch.nn.functional as F

class FlowMatchingLoss(nn.Module):
    def __init__(self, cat_weight=1.0, max_weight=100.0):
        super().__init__()
        self.cat_weight = cat_weight
        self.max_weight = max_weight
        self.ce_loss = nn.CrossEntropyLoss(reduction='mean')

    def forward(self, pos_pred, pos_true, logits_pred, type_true_idx, t_atoms=None):
        if t_atoms is not None:
            mse_per_atom = F.mse_loss(pos_pred, pos_true, reduction='none').mean(dim=-1)
            t = t_atoms.squeeze(-1)
            safe_1_minus_t = torch.clamp(1.0 - t, min=1e-5)
            weights = 1.0 / (safe_1_minus_t ** 2)
            weights = torch.clamp(weights, max=self.max_weight)
            loss_pos = (mse_per_atom * weights).mean()
        else:
            loss_pos = F.mse_loss(pos_pred, pos_true, reduction='mean')

        loss_cat = self.ce_loss(logits_pred, type_true_idx)

        loss_total = loss_pos + self.cat_weight * loss_cat

        return loss_total, {
            "loss_total": loss_total.item(),
            "loss_pos": loss_pos.item(),
            "loss_cat": loss_cat.item()
        }