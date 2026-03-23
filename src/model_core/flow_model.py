import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_cluster import radius, radius_graph

from src.model_core.embeddings import SinusoidalTimeEmbedding
from src.model_core.layers import BipartiteEGNNConv

class EquivariantFlowNet(nn.Module):
    def __init__(
            self,
            hidden_dim,
            num_ligand_classes,
            num_protein_classes,
            num_layers,
            max_radius=12.0,
            max_neighbors=1000,
            num_rbf=128
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_radius = max_radius
        self.num_gaussians = num_rbf
        self.max_neighbors = max_neighbors

        self.time_embedding = SinusoidalTimeEmbedding(hidden_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        self.ligand_node_proj = nn.Linear(num_ligand_classes + hidden_dim, hidden_dim)
        self.protein_node_proj = nn.Linear(num_protein_classes + hidden_dim, hidden_dim)

        self.layers = nn.ModuleList([BipartiteEGNNConv(hidden_dim, num_gaussians=self.num_gaussians, cutoff=self.max_radius) for _ in range(num_layers)])
        self.type_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_ligand_classes)
        )

    def forward(self, batch, t):
        is_lig = batch.is_ligand
        is_prot = ~is_lig

        pos_ligand = batch.x0_pos[is_lig]
        pos_protein = batch.pos[is_prot]

        b_lig = batch.batch[is_lig]
        b_prot = batch.batch[is_prot]

        x_ligand = batch.x0_cat[is_lig]
        x_protein = F.one_hot(batch.x[is_prot], num_classes=self.protein_node_proj.in_features - self.hidden_dim).float()

        t_emb_batch = self.time_mlp(self.time_embedding(t))
        t_emb_lig = t_emb_batch[b_lig]

        h_ligand = self.ligand_node_proj(torch.cat([x_ligand, t_emb_lig], dim=-1))

        t_emb_prot_zeros = torch.zeros((pos_protein.size(0), self.hidden_dim), device=pos_protein.device)
        h_protein = self.protein_node_proj(torch.cat([x_protein, t_emb_prot_zeros], dim=-1))

        edge_index_ll = radius_graph(
            pos_ligand, 
            r=1000.0, 
            batch=b_lig, 
            max_num_neighbors=self.max_neighbors,
            loop=False
        )

        edge_index_pl = radius(
            x=pos_protein, y=pos_ligand,
            r=self.max_radius, batch_x=b_prot, batch_y=b_lig,
            max_num_neighbors=self.max_neighbors
        )

        for layer in self.layers:
            h_ligand = h_ligand + t_emb_lig

            h_ligand, pos_ligand = layer(
                h_lig=h_ligand, pos_lig=pos_ligand,
                h_prot=h_protein, pos_prot=pos_protein,
                edge_index_ll=edge_index_ll, edge_index_pl=edge_index_pl
            )

        type_logits = self.type_predictor(h_ligand)
        x1_pred = pos_ligand

        return x1_pred, type_logits