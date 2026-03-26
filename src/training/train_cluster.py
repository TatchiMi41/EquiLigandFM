import os
import sys
import resource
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

try:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
except Exception as e:
    print(f"⚠️ Не удалось поднять ulimit из Python: {e}")

import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')

@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig):
    config_dict = OmegaConf.to_container(cfg, resolve=True)
    wandb.init(project=cfg.training.project_name, config=config_dict, name="EquiLigandFM_Cluster")
    
    device = torch.device(cfg.model.device if torch.cuda.is_available() else "cpu")
    print(f"🔥 Запуск обучения. Устройство: {device}")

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
        
        val_keys = split_data.get('test', []) if isinstance(split_data, dict) else []
        if len(val_keys) == 0:
            val_keys = split_data.get('val', []) if isinstance(split_data, dict) else []
    except Exception as e:
        print(f"⚠️ Ошибка чтения файла сплита: {e}. Остановка.")
        return

    train_dataset = CrossDockedLMDBDataset(
        db_path=lmdb_path, keys=train_keys, 
        ligand_elements=ligand_elements, protein_elements=protein_elements, transform=ot_transform
    )
    val_dataset = CrossDockedLMDBDataset(
        db_path=lmdb_path, keys=val_keys, 
        ligand_elements=ligand_elements, protein_elements=protein_elements, transform=ot_transform
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=cfg.training.batch_size, shuffle=True, 
        num_workers=8, pin_memory=False, prefetch_factor=2, persistent_workers=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.training.batch_size, shuffle=False, 
        num_workers=0, pin_memory=False
    )

    print(f"📦 Train комплексов: {len(train_dataset)} | Val комплексов: {len(val_dataset)}")

    model = EquivariantFlowNet(
        hidden_dim=cfg.model.hidden_dim, 
        num_ligand_classes=num_lig_cls,
        num_protein_classes=num_prot_cls, 
        num_layers=cfg.model.num_layers, 
        max_radius=cfg.model.graph_radius,
        max_neighbors=cfg.model.max_neighbors,
        num_rbf=cfg.model.num_rbf
    ).to(device)

    matcher = OTFlowMatcher(sigma_min=1e-4).to(device)
    criterion = FlowMatchingLoss(cat_weight=cfg.training.lambda_type).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.training.learning_rate), weight_decay=1e-4)
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.training.epochs, eta_min=1e-6)

    start_epoch = 1
    best_val_loss = float('inf')
    resume_epoch = 0
    checkpoint = None  # <--- ДОБАВЛЕНО: инициализируем переменную заранее

    if os.path.exists(checkpoint_path):
        print(f"🔄 Найден чекпоинт! Читаем файл: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])            
            start_epoch = checkpoint.get('epoch', 0) + 1
            best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            resume_epoch = checkpoint.get('epoch', 0)
            print(f"✅ Полное восстановление: старт с эпохи {start_epoch}, лучший лосс {best_val_loss:.4f}")
        else:
            model.load_state_dict(checkpoint)
            resume_epoch = 20
            start_epoch = 21
            best_val_loss = 0.6299 
            print("⚠️ Загружен старый формат (только веса). Оптимизатор и LR стартуют с нуля.")

    for param_group in optimizer.param_groups:
        param_group.setdefault('initial_lr', param_group['lr'])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=cfg.training.epochs, 
        last_epoch=resume_epoch if resume_epoch > 0 else -1,
        eta_min=1e-6
    )

    if checkpoint is not None and isinstance(checkpoint, dict) and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict'] is not None:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    current_lr = optimizer.param_groups[0]['lr']
    print(f"📉 Текущий Learning Rate: {current_lr:.2e}")

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    epochs = cfg.training.epochs

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        epoch_loss, epoch_pos, epoch_cat = 0.0, 0.0, 0.0
        
        pbar = tqdm(train_loader, desc=f"Train Ep {epoch}/{epochs}")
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

            t_atoms_lig = t_batch[b_lig]

            batch.x0_pos = batch.x0_pos.clone()
            batch.x0_pos[is_lig] = pos_t
            batch.x0_cat = batch.x0_cat.clone()
            batch.x0_cat[is_lig] = x_t_type

            x1_pred, type_logits = model(batch, t_batch)

            loss_total, metrics = criterion(x1_pred, pos_1, type_logits, batch.x[is_lig], t_atoms_lig)
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += float(metrics['loss_total'])
            epoch_pos += float(metrics['loss_pos'])
            epoch_cat += float(metrics['loss_cat'])
            pbar.set_postfix({"L": f"{metrics['loss_total']:.3f}"})

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        avg_train_loss = epoch_loss / len(train_loader)
        avg_train_pos = epoch_pos / len(train_loader)
        avg_train_cat = epoch_cat / len(train_loader)

        if len(val_loader) > 0:
            model.eval()
            val_loss, val_pos, val_cat = 0.0, 0.0, 0.0
            
            num_val_passes = 10 
            
            with torch.no_grad():
                pbar_val = tqdm(range(num_val_passes), desc=f"Val Ep {epoch}/{epochs} (MC: 10)", leave=False)
                for _ in pbar_val:
                    for batch in val_loader:
                        batch = batch.to(device)
                        is_lig = batch.is_ligand
                        
                        pos_1 = batch.pos[is_lig]
                        pos_0 = batch.x0_pos[is_lig].clone()
                        x_1 = F.one_hot(batch.x[is_lig], num_classes=num_lig_cls).float()
                        x_0 = batch.x0_cat[is_lig].clone()
                        b_lig = batch.batch[is_lig]

                        pos_t, x_t_type, t_batch = matcher(pos_1, pos_0, x_1, x_0, b_lig)

                        t_atoms_lig = t_batch[b_lig]

                        batch.x0_pos = batch.x0_pos.clone()
                        batch.x0_pos[is_lig] = pos_t
                        batch.x0_cat = batch.x0_cat.clone()
                        batch.x0_cat[is_lig] = x_t_type

                        x1_pred, type_logits = model(batch, t_batch)
                        _, metrics = criterion(x1_pred, pos_1, type_logits, batch.x[is_lig], t_atoms_lig)

                        val_loss += metrics['loss_total']
                        val_pos += metrics['loss_pos']
                        val_cat += metrics['loss_cat']

            total_val_batches = len(val_loader) * num_val_passes
            
            avg_val_loss = val_loss / total_val_batches
            avg_val_pos = val_pos / total_val_batches
            avg_val_cat = val_cat / total_val_batches
            
            wandb.log({
                "epoch": epoch, 
                "train/epoch_loss": avg_train_loss, 
                "train/epoch_pos": avg_train_pos, 
                "train/epoch_cat": avg_train_cat, 
                "train/learning_rate": current_lr,
                "val/epoch_loss": avg_val_loss, 
                "val/epoch_pos": avg_val_pos, 
                "val/epoch_cat": avg_val_cat
            })
            
            print(f"✅ Эпоха {epoch} | Train L: {avg_train_loss:.4f} | Val L: {avg_val_loss:.4f} (Pos: {avg_val_pos:.4f}, Cat: {avg_val_cat:.4f})")

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                
                checkpoint_dict = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                    'best_val_loss': best_val_loss
                }
                torch.save(checkpoint_dict, checkpoint_path)
                print(f"💾 Улучшение на валидации! Полный чекпоинт сохранен (Val Loss: {best_val_loss:.4f})")

                artifact = wandb.Artifact(
                    name=f"model-{wandb.run.id} epoch-{epoch} val_loss-{best_val_loss:.4f}",
                    type="model",
                    description=f"Чекпоинт модели на эпохе {epoch} с валидационным лоссом {best_val_loss:.4f}",
                    metadata={"epoch": epoch, "val_loss": best_val_loss}
                )
                artifact.add_file(checkpoint_path)
                wandb.log_artifact(artifact, aliases=["latest", f"epoch_{epoch}"])
                print(f"☁️ Модель успешно загружена в облако W&B (версия для эпохи {epoch})")
        else:
            wandb.log({
                "epoch": epoch, 
                "train/epoch_loss": avg_train_loss,
                "train/epoch_pos": avg_train_pos, 
                "train/epoch_cat": avg_train_cat, 
                "train/learning_rate": current_lr
            })
            print(f"✅ Эпоха {epoch} | Train L: {avg_train_loss:.4f}")

    wandb.finish()
    print("🎉 Обучение завершено!")

if __name__ == "__main__":
    main()