import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from scipy.optimize import linear_sum_assignment
from torch.distributions.dirichlet import Dirichlet

class OptimalTransportNoiseTransform:
    def __init__(self, num_classes: int, alpha: float = 1.0):
        self.num_classes = num_classes
        self.alpha = alpha

    def __call__(self, data: Data) -> Data:
        is_ligand = data.is_ligand
        pos_ligand = data.pos[is_ligand]
        x_ligand = data.x[is_ligand]
        device = pos_ligand.device

        # 1. Непрерывный шум (3D координаты)
        x0_pos = torch.randn_like(pos_ligand)
        x0_pos = x0_pos - x0_pos.mean(dim=0, keepdim=True)

        # 2. Дискретный шум (Симплекс Дирихле вместо гауссовского)
        alpha_tensor = torch.full((self.num_classes,), self.alpha, device=device)
        dirichlet_dist = Dirichlet(alpha_tensor)
        x0_cat_probs = dirichlet_dist.sample((pos_ligand.size(0),))

        # Целевые типы атомов (One-hot)
        x_ligand_onehot = F.one_hot(x_ligand, num_classes=self.num_classes).float()

        # Оптимальный транспорт
        dist_pos = torch.cdist(x0_pos, pos_ligand).pow(2)
        dist_cat = torch.cdist(x0_cat_probs, x_ligand_onehot).pow(2)
        dist_matrix = (dist_pos + self.alpha * dist_cat).numpy()

        row_ind, col_ind = linear_sum_assignment(dist_matrix)

        x0_pos_matched = torch.empty_like(x0_pos)
        x0_pos_matched[col_ind] = x0_pos[row_ind]

        x0_cat_matched = torch.empty_like(x0_cat_probs)
        x0_cat_matched[col_ind] = x0_cat_probs[row_ind]

        # Сохранение в Data
        pos_total = data.pos.clone()
        pos_total[is_ligand] = x0_pos_matched
        data.x0_pos = pos_total

        cat_total = torch.zeros((data.x.size(0), self.num_classes), dtype=torch.float32, device=device)
        cat_total[is_ligand] = x0_cat_matched
        data.x0_cat = cat_total

        return data