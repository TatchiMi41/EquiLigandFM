import math
import torch
import torch.nn as nn

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor):
        t = t.view(-1, 1)
        t_scaled = t * 1000.0
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=t.device) * -embeddings)
        embeddings = t_scaled * embeddings[None, :]

        return torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)