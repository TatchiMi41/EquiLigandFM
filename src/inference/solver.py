import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.data import Data

class EulerSolver:
    def __init__(self, model: nn.Module, num_steps: int = 50):
        self.model = model
        self.num_steps = num_steps

        self.empirical_n_dist = [0.001, 0.002, 0.005, 0.010, 0.018, 0.025, 0.035, 0.048, 0.060, 0.070,
                                 0.078, 0.082, 0.080, 0.075, 0.068, 0.058, 0.048, 0.040, 0.032, 0.025,
                                 0.020, 0.016, 0.012, 0.010, 0.008, 0.007, 0.006, 0.005, 0.004, 0.003,
                                 0.002, 0.002, 0.002, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001]
        self.n_range = np.arange(5, 5 + len(self.empirical_n_dist))
        self.empirical_n_dist = np.array(self.empirical_n_dist) / sum(self.empirical_n_dist)

    def sample_num_atoms(self):
        return np.random.choice(self.n_range, p=self.empirical_n_dist)
    
    def compute_steric_potential(self, x_lig: torch.Tensor, x_prot: torch.Tensor):
        diff_lp = x_lig.unsqueeze(1) - x_prot.unsqueeze(0)
        dists_lp = torch.sqrt(torch.sum(diff_lp ** 2, dim=-1) + 1e-8)
        
        cutoff_lp = 2.4 
        rep_lp = torch.where(dists_lp < cutoff_lp, (cutoff_lp - dists_lp) ** 2, torch.zeros_like(dists_lp)).sum()

        diff_ll = x_lig.unsqueeze(1) - x_lig.unsqueeze(0)
        dists_ll = torch.sqrt(torch.sum(diff_ll ** 2, dim=-1) + 1e-8)
        
        cutoff_ll = 1.4

        eye_mask = torch.eye(x_lig.size(0), dtype=torch.bool, device=dists_ll.device)
        dists_ll_safe = dists_ll + eye_mask.float() * 1e4
        rep_ll = torch.where(dists_ll_safe < cutoff_ll, (cutoff_ll - dists_ll_safe) ** 2, torch.zeros_like(dists_ll_safe)).sum()

        return rep_lp + rep_ll
    
    def softcore_lennard_jones(x_lig: torch.Tensor, x_prot: torch.Tensor,
                               sigma: float = 3.5, epsilon: float = 0.5, 
                               alpha: float = 0.2, cutoff: float = 8.0):
        diff_lp = x_lig.unsqueeze(1) - x_prot.unsqueeze(0)
        dists_lp = torch.sqrt(torch.sum(diff_lp ** 2, dim=-1) + 1e-8)
        r_sigma_6 = (dists_lp / sigma) ** 6
        soft_term = 1.0 / (alpha + r_sigma_6)
        lj_energy = 4.0 * epsilon * (soft_term ** 2 - soft_term)

        mask = (dists_lp < cutoff).float
        return torch.sum(lj_energy * mask)
    
    def generate(self, protein_pos: torch.Tensor, protein_types: torch.Tensor, 
                 num_ligand_atoms: int = None, guidance_scale: float = 1.0, 
                 fixed_noise_pos: torch.Tensor = None, fixed_noise_cat: torch.Tensor = None,
                 temperature: float = 1.0, ode_steps: int = None):
        device = protein_pos.device
        self.model.eval()

        steps = ode_steps if ode_steps is not None else self.num_steps
        dt = 1.0 / steps

        if num_ligand_atoms is None:
            if fixed_noise_pos is not None:
                num_ligand_atoms = fixed_noise_pos.size(0)
            else:
                num_ligand_atoms = int(self.sample_num_atoms())

        num_ligand_classes = self.model.type_predictor[-1].out_features

        if fixed_noise_pos is not None:
            x_t = fixed_noise_pos.clone()
        else:
            x_t = torch.randn((num_ligand_atoms, 3), device=device) * temperature
            x_t = x_t - x_t.mean(dim=0, keepdim=True)

        if fixed_noise_cat is not None:
            x0_type_start = fixed_noise_cat.clone()
            h_t = x0_type_start.clone()
        else:
            x0_cat_logits = torch.randn((num_ligand_atoms, num_ligand_classes), device=device) * temperature
            x0_type_start = F.softmax(x0_cat_logits, dim=-1)
            h_t = x0_type_start.clone()

        N_tot = num_ligand_atoms + protein_pos.size(0)
        is_ligand = torch.zeros(N_tot, dtype=torch.bool, device=device)
        is_ligand[:num_ligand_atoms] = True

        batch_idx = torch.zeros(N_tot, dtype=torch.long, device=device)
        x_total = torch.zeros(N_tot, dtype=torch.long, device=device)
        x_total[~is_ligand] = protein_types

        pos_total = torch.zeros((N_tot, 3), device=device)
        pos_total[~is_ligand] = protein_pos 

        final_x1_pred = None
        final_s_pred = None

        for step in range(steps):
            t_val = step / steps
            t_batch = torch.tensor([[t_val]], device=device)

            with torch.no_grad():
                x0_cat_total = torch.zeros((N_tot, num_ligand_classes), device=device)
                x0_cat_total[is_ligand] = h_t

                x0_pos_total = torch.zeros((N_tot, 3), device=device)
                x0_pos_total[is_ligand] = x_t
                x0_pos_total[~is_ligand] = protein_pos

                batch_data = Data(
                    pos=pos_total, x0_pos=x0_pos_total, x=x_total,
                    x0_cat=x0_cat_total, is_ligand=is_ligand, batch=batch_idx
                )

                x1_pred, s_pred = self.model(batch_data, t_batch)
            
            final_x1_pred = x1_pred.clone()
            final_s_pred = s_pred.clone()

            safe_dt = max(1.0 - t_val, 1e-3)
            v_pred = (x1_pred - x_t) / safe_dt

            if guidance_scale > 0.0:
                with torch.enable_grad():
                    x_t_energy = x_t.detach().requires_grad_(True)
                    x1_hat = x_t_energy + (1.0 - t_val) * v_pred.detach()
                    steric_energy = self.compute_steric_potential(x1_hat, protein_pos)

                    if steric_energy.item() > 0:
                        physics_force = torch.autograd.grad(outputs=steric_energy, inputs=x_t_energy)[0]
                    else:
                        physics_force = torch.zeros_like(x_t)

                time_scale = t_val ** 2
                f_norm = torch.sqrt(torch.sum(physics_force ** 2, dim=-1, keepdim=True) + 1e-8)
                physics_force_clipped = physics_force * torch.clamp(10.0 / f_norm, max=1.0)
                alpha_t = guidance_scale * time_scale if t_val > 0.2 else 0.0
            else:
                alpha_t = 0.0
                physics_force_clipped = 0.0

            guided_v = v_pred - alpha_t * physics_force_clipped
            x_t = x_t + guided_v * dt

            t_next = min(t_val + dt, 1.0)
            x1_pred_types = torch.softmax(s_pred, dim=-1)
            h_t = t_next * x1_pred_types + (1.0 - t_next) * x0_type_start

        final_type_indices = torch.argmax(final_s_pred, dim=-1)
        x1_clean = final_x1_pred

        return x1_clean, final_type_indices