import torch
import torch.nn as nn
import math
from torch_geometric.utils import scatter

def cosine_cutoff(dist: torch.Tensor, cutoff: float = 12.0):
    return torch.where(
        dist < cutoff,
        0.5 * (1.0 + torch.cos(math.pi * dist / cutoff)),
        torch.zeros_like(dist)
    )


class GaussianSmearing(nn.Module):
    def __init__(self, start: float = 0.0, stop: float = 12.0, num_gaussians: int = 32):
        super().__init__()
        offset = torch.linspace(start, stop, num_gaussians)
        self.coeff = -0.5 / (offset[1] - offset[0]).item() ** 2
        self.register_buffer("offset", offset)

    def forward(self, dist: torch.Tensor):
        dist = dist.view(-1, 1) - self.offset.view(1, -1)
        return torch.exp(self.coeff * dist ** 2)
    

class BipartiteEGNNConv(nn.Module):
    def __init__(self, hidden_dim, num_gaussians=32, cutoff=12.0):
        super().__init__()
        self.cutoff = cutoff
        self.rbf = GaussianSmearing(0.0, cutoff, num_gaussians=num_gaussians)
        
        self.msg_mlp_ll = nn.Sequential(
            nn.Linear(hidden_dim * 2 + num_gaussians, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU()
        )
        self.coord_mlp_ll = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1)
        )

        self.msg_mlp_pl = nn.Sequential(
            nn.Linear(hidden_dim * 2 + num_gaussians, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU()
        )
        self.coord_mlp_pl = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1)
        )

        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        nn.init.zeros_(self.coord_mlp_ll[-1].weight)
        nn.init.zeros_(self.coord_mlp_ll[-1].bias)
        nn.init.zeros_(self.coord_mlp_pl[-1].weight)
        nn.init.zeros_(self.coord_mlp_pl[-1].bias)

    def forward(self, h_lig, pos_lig, h_prot, pos_prot, edge_index_ll, edge_index_pl):
        row_ll, col_ll = edge_index_ll
        dist_vec_ll = pos_lig[row_ll] - pos_lig[col_ll]
        dist_ll = torch.sqrt(torch.sum(dist_vec_ll ** 2, dim=-1) + 1e-6)

        dir_ll = dist_vec_ll / (dist_ll.unsqueeze(-1))
        rbf_feat_ll = self.rbf(dist_ll)

        msg_input_ll = torch.cat([h_lig[row_ll], h_lig[col_ll], rbf_feat_ll], dim=-1)
        m_ij_ll = self.msg_mlp_ll(msg_input_ll)

        coord_weight_ll = self.coord_mlp_ll(m_ij_ll)
        pos_shift_ij_ll = coord_weight_ll * dir_ll

        pos_shift_i_ll = scatter(pos_shift_ij_ll, row_ll, dim=0, dim_size=pos_lig.size(0), reduce="mean")
        m_i_ll = scatter(m_ij_ll, row_ll, dim=0, dim_size=h_lig.size(0), reduce="mean")

        idx_lig, idx_prot = edge_index_pl
        dist_vec_pl = pos_lig[idx_lig] - pos_prot[idx_prot]
        dist_pl = torch.sqrt(torch.sum(dist_vec_pl ** 2, dim=-1) + 1e-6)

        dir_pl = dist_vec_pl / (dist_pl.unsqueeze(-1))
        rbf_feat_pl = self.rbf(dist_pl)

        env_pl = cosine_cutoff(dist_pl, self.cutoff).unsqueeze(-1)

        msg_input_pl = torch.cat([h_lig[idx_lig], h_prot[idx_prot], rbf_feat_pl], dim=-1)
        m_ij_pl = self.msg_mlp_pl(msg_input_pl) * env_pl

        coord_weight_pl = self.coord_mlp_pl(m_ij_pl)
        pos_shift_ij_pl = coord_weight_pl * dir_pl * env_pl

        pos_shift_i_pl = scatter(pos_shift_ij_pl, idx_lig, dim=0, dim_size=pos_lig.size(0), reduce="mean")
        m_i_pl = scatter(m_ij_pl, idx_lig, dim=0, dim_size=h_lig.size(0), reduce="mean")

        pos_lig_out = pos_lig + pos_shift_i_ll + pos_shift_i_pl

        h_update = self.node_mlp(torch.cat([h_lig, m_i_ll, m_i_pl], dim=-1))
        h_lig_out = h_lig + h_update

        return h_lig_out, pos_lig_out