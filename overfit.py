import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from tqdm import tqdm
import wandb
import os

from src.dataloaders.lmdb_dataset import CrossDockedLMDBDataset
from src.model_core.flow_model import EquivariantFlowNet
from src.dataloaders.transforms import OptimalTransportNoiseTransform
from src.training.loss import FlowMatchingLoss
from src.training.flow import OTFlowMatcher
from src.utils.atomic_features import build_atom_mapping

def main():
    wandb.init(project="EquiLigandFM", name="absolute_overfit")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Запуск абсолютного оверфита на устройстве: {device}")

    ligand_elements = [6, 7, 8, 9, 15, 16, 17, 35, 53]
    protein_elements = [6, 7, 8, 16]

    _, _, num_ligand_classes = build_atom_mapping(ligand_elements)
    _, _, num_protein_classes = build_atom_mapping(protein_elements)
    
    hidden_dim = 128
    ot_transform = OptimalTransportNoiseTransform(num_classes=num_ligand_classes)

    split_path = 'datasets/crossdocked/crossdocked_pocket10_pose_split.pt'
    try:
        split_data = torch.load(split_path)
        keys = split_data['train'][:1] if isinstance(split_data, dict) else split_data[:1]
    except Exception as e:
        print(f"⚠️ Ошибка чтения сплита: {e}. Используем dummy ключи.")
        keys = [str(i).encode('ascii') for i in range(1)]

    dataset = CrossDockedLMDBDataset(
        db_path="datasets/crossdocked/lmdb_dir", keys=keys, 
        ligand_elements=ligand_elements, protein_elements=protein_elements, transform=ot_transform
    )
    
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    batch = next(iter(loader)).to(device)
    
    print(f"📦 Батч загружен. Всего узлов: {batch.num_nodes}, Графов: {batch.num_graphs}")

    pure_noise_pos = batch.x0_pos.clone()
    pure_noise_cat = batch.x0_cat.clone()

    model = EquivariantFlowNet(
        hidden_dim=hidden_dim, num_ligand_classes=num_ligand_classes,
        num_protein_classes=num_protein_classes, num_layers=6
    ).to(device)

    matcher = OTFlowMatcher(sigma_min=1e-4).to(device)
    criterion = FlowMatchingLoss(cat_weight=2.0).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    epochs = 1500
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    model.train()
    pbar = tqdm(range(epochs), desc="Overfitting")
    
    for epoch in pbar:
        optimizer.zero_grad()

        is_lig = batch.is_ligand
        pos_1 = batch.pos[is_lig]
        pos_0 = pure_noise_pos[is_lig] 
        x_1 = F.one_hot(batch.x[is_lig], num_classes=num_ligand_classes).float()
        x_0 = pure_noise_cat[is_lig]
        b_lig = batch.batch[is_lig]

        pos_t, x_t_type, t_batch = matcher(pos_1, pos_0, x_1, x_0, b_lig)

        t_atoms_lig = t_batch[b_lig]

        batch.x0_pos = pure_noise_pos.clone()
        batch.x0_pos[is_lig] = pos_t
        batch.x0_cat = pure_noise_cat.clone()
        batch.x0_cat[is_lig] = x_t_type

        x1_pred, type_logits = model(batch, t_batch)

        loss_total, metrics = criterion(x1_pred, pos_1, type_logits, batch.x[is_lig], t_atoms_lig)

        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        wandb.log({
            "epoch": epoch, "loss_total": metrics["loss_total"], 
            "loss_pos": metrics["loss_pos"], "loss_cat": metrics["loss_cat"], "lr": scheduler.get_last_lr()[0]
        })

        if epoch % 10 == 0:
            pbar.set_postfix({"Loss": f"{metrics['loss_total']:.4f}", "Pos": f"{metrics['loss_pos']:.4f}"})

    print("✅ Тест оверфита завершен.")
    wandb.finish()

    print("\n🧪 Запуск решателя ОДУ для проверки геометрии...")
    from src.inference.solver import EulerSolver

    b_idx = 0
    mask_prot = (batch.batch == b_idx) & (~batch.is_ligand)
    mask_lig = (batch.batch == b_idx) & batch.is_ligand

    prot_pos = batch.pos[mask_prot]
    prot_types = batch.x[mask_prot]
    true_lig_pos = batch.pos[mask_lig]
    true_lig_types = batch.x[mask_lig]

    fixed_noise_pos = pure_noise_pos[mask_lig]
    fixed_noise_cat = pure_noise_cat[mask_lig]

    solver = EulerSolver(model, num_steps=50)

    gen_lig_pos, gen_lig_types = solver.generate(
        protein_pos=prot_pos, protein_types=prot_types, num_ligand_atoms=true_lig_pos.size(0),
        guidance_scale=0.0, fixed_noise_pos=fixed_noise_pos, fixed_noise_cat=fixed_noise_cat
    )

    os.makedirs("outputs", exist_ok=True)
    def save_xyz(filepath, pos, types_idx, elements_list):
        atomic_symbols = {6: 'C', 7: 'N', 8: 'O', 9: 'F', 15: 'P', 16: 'S', 17: 'Cl', 35: 'Br', 53: 'I'}
        with open(filepath, 'w') as f:
            f.write(f"{pos.size(0)}\n\n")
            for p, t_idx in zip(pos, types_idx):
                idx = t_idx.item()
                atom_num = elements_list[idx] if idx < len(elements_list) else 6
                sym = atomic_symbols.get(atom_num, 'C')
                f.write(f"{sym} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")

    save_xyz("outputs/val_protein.xyz", prot_pos, prot_types, protein_elements)
    save_xyz("outputs/val_ligand_true.xyz", true_lig_pos, true_lig_types, ligand_elements)
    save_xyz("outputs/val_ligand_gen.xyz", gen_lig_pos, gen_lig_types, ligand_elements)
    
    print("🎯 Успех! Сохранены файлы для PyMOL.")

if __name__ == "__main__":
    main()