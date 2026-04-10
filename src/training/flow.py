import torch
import torch.nn as nn

class OTFlowMatcher(nn.Module):
    def __init__(self, sigma_min=1e-4):
        super().__init__()
        self.sigma_min = sigma_min

    def sample_time(self, batch_size: int, device: torch.device):
        t = torch.rand((batch_size, 1), device=device)
        return t * (1.0 - 2 * self.sigma_min) + self.sigma_min
    
    def forward(self, pos_1, pos_0, x_1, x_0, batch_idx):
        device = pos_1.device
        num_graphs = int(batch_idx.max()) + 1

        t_batch = self.sample_time(num_graphs, device)
        t_atoms = t_batch[batch_idx]

        pos_t = t_atoms * pos_1 + (1.0 - t_atoms) * pos_0
        x_t_type = t_atoms * x_1 + (1.0 - t_atoms) * x_0
        
        return pos_t, x_t_type, t_batch