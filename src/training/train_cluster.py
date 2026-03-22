import os
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from tqdm import tqdm
import wandb

import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.utils import to_absolute_path

from src.dataloaders.lmdb_dataset import CrossDockedLMDBDataset
from src.model_core.flow_model import EquivariantFlowNet
from src.dataloaders.transforms import OptimalTransportNoiseTransform
from src.training.loss import FlowMatchingLoss
from src.training.flow import OTFlowMatcher
from src.utils.atomic_features import build_atom_mapping

@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig):
    config_dict = OmegaConf.to_container(cfg, resolve=True)
    
    wandb.init(
        project=cfg.training.project_name, 
        config=config_dict, 
        name="EquiLigandFM_Cluster_Train"
    )
    
    device = torch.device(cfg.model.device if torch.cuda.is_available() else "cpu")
    print(f"🔥 Запуск кластерного обучения. Устройство: {device}")

    lmdb_path = to_absolute_path(cfg.data.lmdb_path)
    split_file = to_absolute_path(cfg.data.split_file)
    checkpoint_path = to_absolute_path(cfg.model.checkpoint_path)

    ligand_elements = [int(x) for x in cfg.data.ligand_atoms]
    
    prot_symbol_to_num = {"C": 6, "N": 7, "O": 8, "S": 16}
    protein_elements = [prot_symbol_to_num.get(x, 6) for x in cfg.data.protein_atoms]

    _, _, num_lig_cls = build_atom_mapping(ligand_elements)
    _, _, num_prot_cls = build_atom_mapping(protein_elements)

    ot_transform = OptimalTransportNoiseTransform(num_classes=num_lig_cls)

    try:
        split_data = torch.load(split_file)
        train_keys = split_data['train'] if isinstance(split_data, dict) else split_data
    except Exception as e:
        print(f"⚠️ Ошибка чтения файла сплита {split_file}: {e}. Остановка.")
        return

    train_dataset = CrossDockedLMDBDataset(
        db_path=lmdb_path, 
        keys=train_keys, 
        ligand_elements=ligand_elements,
        protein_elements=protein_elements,
        transform=ot_transform
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=cfg.training.batch_size, 
        shuffle=True, 
        num_workers=16,        
        pin_memory=True       
    )

    print(f"📦 Размер датасета: {len(train_dataset)} комплексов. Размер батча: {cfg.training.batch_size}")

    model = EquivariantFlowNet(
        hidden_dim=cfg.model.hidden_dim,
        num_ligand_classes=num_lig_cls,
        num_protein_classes=num_prot_cls,
        num_layers=cfg.model.num_layers,
        max_radius=cfg.model.graph_radius
    ).to(device)

    matcher = OTFlowMatcher(sigma_min=1e-4).to(device)
    criterion = FlowMatchingLoss(cat_weight=cfg.training.lambda_type).to(device)
    
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=float(cfg.training.learning_rate), 
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.training.epochs, eta_min=1e-6)

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    best_loss = float('inf')
    epochs = cfg.training.epochs

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss, epoch_pos, epoch_cat = 0.0, 0.0, 0.0
        
        pbar = tqdm(train_loader, desc=f"Эпоха {epoch}/{epochs}")
        for batch in pbar:
            batch = batch.to(device)
            optimizer.zero_grad()

            is_lig = batch.is_ligand
            
            pos_1 = batch.pos[is_lig]
            pos_0 = batch.x0_pos[is_lig].clone()
            
            x_1 = F.one_hot(batch.x[is_lig], num_classes=num_lig_cls).float()
            x_0 = batch.x0_cat[is_lig].clone()
            b_lig = batch.batch[is_lig]

            pos_t, x_t_type, t_batch = matcher(pos_1, pos_0, x_1, x_0, b_lig)

            batch.x0_pos = batch.x0_pos.clone()
            batch.x0_pos[is_lig] = pos_t
            
            batch.x0_cat = batch.x0_cat.clone()
            batch.x0_cat[is_lig] = x_t_type

            x1_pred, type_logits = model(batch, t_batch)

            loss_total, metrics = criterion(x1_pred, pos_1, type_logits, batch.x[is_lig])
            loss_total.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()

            epoch_loss += metrics['loss_total']
            epoch_pos += metrics['loss_pos']
            epoch_cat += metrics['loss_cat']

            pbar.set_postfix({
                "L": f"{metrics['loss_total']:.3f}", 
                "Pos": f"{metrics['loss_pos']:.3f}"
            })

            wandb.log({
                "train/step_loss_total": metrics['loss_total'],
                "train/step_loss_pos": metrics['loss_pos'],
                "train/step_loss_cat": metrics['loss_cat']
            })

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        avg_loss = epoch_loss / len(train_loader)
        avg_pos = epoch_pos / len(train_loader)
        avg_cat = epoch_cat / len(train_loader)
        
        wandb.log({
            "epoch": epoch, 
            "train/epoch_loss": avg_loss,
            "train/epoch_pos": avg_pos,
            "train/epoch_cat": avg_cat,
            "train/learning_rate": current_lr
        })
        
        print(f"✅ Эпоха {epoch} | Total: {avg_loss:.4f} | Pos: {avg_pos:.4f} | Cat: {avg_cat:.4f} | LR: {current_lr:.2e}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), checkpoint_path)
            print(f"💾 Сохранен лучший чекпоинт (Loss: {best_loss:.4f}) -> {checkpoint_path}")

    wandb.finish()
    print("🎉 Обучение успешно завершено!")

if __name__ == "__main__":
    main()