import torch
import torch.nn as nn
import math
from torch_geometric.utils import scatter, softmax

def cosine_cutoff(dist: torch.Tensor, cutoff: float = 12.0):
    """
    Гладкая функция отсечения, гарантирующая нулевое влияние атомов за пределами радиуса.
    """
    return torch.where(
        dist < cutoff,
        0.5 * (1.0 + torch.cos(math.pi * dist / cutoff)),
        torch.zeros_like(dist)
    )

class GaussianSmearing(nn.Module):
    def __init__(self, start: float = 0.0, stop: float = 12.0, num_gaussians: int = 32):
        super().__init__()
        offset = torch.linspace(start, stop, num_gaussians)
        self.coeff = -0.5 / (offset[1] - offset).item() ** 2
        self.register_buffer("offset", offset)

    def forward(self, dist: torch.Tensor):
        dist = dist.view(-1, 1) - self.offset.view(1, -1)
        return torch.exp(self.coeff * dist ** 2)

class EquivariantCrossAttention(nn.Module):
    """
    Модуль эквивариантного перекрестного внимания для гетерогенных взаимодействий (Белок -> Лиганд).
    """
    def __init__(self, hidden_dim: int, num_rbf: int = 32, num_heads: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        assert hidden_dim % num_heads == 0, "hidden_dim должен делиться нацело на num_heads"

        # Линейные проекции Q (запрос от лиганда), K, V (ключ и значение от белка)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Обработка радиальных признаков для добавления геометрического смещения (bias)
        self.edge_mlp = nn.Sequential(
            nn.Linear(num_rbf, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.attn_bias_proj = nn.Linear(hidden_dim, num_heads, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Эквивариантный сдвиг координат
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, bias=False)
        )
        
        # Инициализация нулями для стабильного старта ODE
        nn.init.zeros_(self.coord_mlp[-1].weight)

    def forward(self, h_lig, pos_lig, h_prot, pos_prot, edge_index_pl, rbf_feat_pl, env_pl):
        idx_lig, idx_prot = edge_index_pl
        num_edges = idx_lig.size(0)
        
        # Защита от пустых графов (если лиганд оказался слишком далеко)
        if num_edges == 0:
            return torch.zeros_like(h_lig), torch.zeros_like(pos_lig)

        q = self.q_proj(h_lig).view(-1, self.num_heads, self.head_dim) 
        k = self.k_proj(h_prot).view(-1, self.num_heads, self.head_dim)
        v = self.v_proj(h_prot).view(-1, self.num_heads, self.head_dim)

        q_i = q[idx_lig]
        k_j = k[idx_prot]
        v_j = v[idx_prot]

        edge_feat = self.edge_mlp(rbf_feat_pl)
        attn_bias = self.attn_bias_proj(edge_feat)

        # Вычисление внимания с геометрическим смещением
        alpha = (q_i * k_j).sum(dim=-1) / math.sqrt(self.head_dim)
        alpha = alpha + attn_bias

        # Нормализация Softmax
        alpha = softmax(alpha, idx_lig, dim=0, num_nodes=h_lig.size(0))
        
        # Обновление скрытых признаков (с учетом косинусного сглаживания)
        out_v = (alpha.unsqueeze(-1) * v_j).view(num_edges, self.hidden_dim)
        out_v = out_v * env_pl 
        
        m_i_pl = torch.zeros_like(h_lig)
        m_i_pl.scatter_add_(0, idx_lig.unsqueeze(-1).expand_as(out_v), out_v)
        m_i_pl = self.out_proj(m_i_pl)

        # Эквивариантный расчет сдвига координат
        diff_vec = pos_lig[idx_lig] - pos_prot[idx_prot]
        mean_alpha = alpha.mean(dim=-1, keepdim=True)
        
        # Сдвиг масштабируется вниманием и сглаживанием
        coord_weights = self.coord_mlp(edge_feat) * mean_alpha * env_pl 
        
        pos_shift_ij = diff_vec * coord_weights
        pos_shift_i_pl = torch.zeros_like(pos_lig)
        pos_shift_i_pl.scatter_add_(0, idx_lig.unsqueeze(-1).expand_as(pos_shift_ij), pos_shift_ij)

        return m_i_pl, pos_shift_i_pl

class BipartiteEGNNConv(nn.Module):
    def __init__(self, hidden_dim, num_gaussians=32, cutoff=12.0):
        super().__init__()
        self.cutoff = cutoff
        self.rbf = GaussianSmearing(0.0, cutoff, num_gaussians=num_gaussians)
        
        # 1. Внутримолекулярная сеть (Лиганд-Лиганд) — классический EGNN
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
        
        # 2. Межмолекулярная сеть (Белок-Лиганд) — Трансформер (Cross-Attention)
        self.cross_attention_pl = EquivariantCrossAttention(
            hidden_dim=hidden_dim, 
            num_rbf=num_gaussians, 
            num_heads=4
        )

        # 3. Финальная агрегация состояний узла
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        nn.init.zeros_(self.coord_mlp_ll[-1].weight)
        nn.init.zeros_(self.coord_mlp_ll[-1].bias)

    def forward(self, h_lig, pos_lig, h_prot, pos_prot, edge_index_ll, edge_index_pl):
        # ==========================================
        # БЛОК 1: Лиганд-Лиганд (Создание молекулярного каркаса)
        # ==========================================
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

        # ==========================================
        # БЛОК 2: Белок-Лиганд (Поиск фармакофорных точек)
        # ==========================================
        idx_lig, idx_prot = edge_index_pl
        dist_vec_pl = pos_lig[idx_lig] - pos_prot[idx_prot]
        dist_pl = torch.sqrt(torch.sum(dist_vec_pl ** 2, dim=-1) + 1e-6)
        
        rbf_feat_pl = self.rbf(dist_pl)
        env_pl = cosine_cutoff(dist_pl, self.cutoff).unsqueeze(-1)

        # Вызов модуля Cross-Attention вместо старого усредняющего перцептрона
        m_i_pl, pos_shift_i_pl = self.cross_attention_pl(
            h_lig=h_lig, 
            pos_lig=pos_lig, 
            h_prot=h_prot, 
            pos_prot=pos_prot, 
            edge_index_pl=edge_index_pl, 
            rbf_feat_pl=rbf_feat_pl,
            env_pl=env_pl
        )

        # ==========================================
        # БЛОК 3: Интеграция и обновление
        # ==========================================
        # Суперпозиция векторных полей (от каркаса лиганда и от влияния белка)
        pos_lig_out = pos_lig + pos_shift_i_ll + pos_shift_i_pl

        # Обновление скрытых химических признаков
        h_update = self.node_mlp(torch.cat([h_lig, m_i_ll, m_i_pl], dim=-1))
        h_lig_out = h_lig + h_update

        return h_lig_out, pos_lig_out