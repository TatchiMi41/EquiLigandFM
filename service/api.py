import os
import uvicorn
import torch
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Depends, Request
from pydantic import BaseModel
from typing import Optional
from rdkit import Chem

from configs.service_config import get_settings, Settings
from src.utils.atomic_features import process_molecule, build_atom_mapping
from src.model_core.flow_model import EquivariantFlowNet
from src.inference.solver import EulerSolver
from src.utils.reconstruct import reconstruct_molecule

@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    
    device_str = settings.preferred_device if torch.cuda.is_available() and settings.preferred_device == "cuda" else "cpu"
    device = torch.device(device_str)

    ligand_elements = [int(x) for x in settings.ligand_atoms]
    prot_symbol_to_num = {"C": 6, "N": 7, "O": 8, "S": 16}
    protein_elements = [prot_symbol_to_num.get(x, 6) for x in settings.protein_atoms]

    _, _, num_lig_cls = build_atom_mapping(ligand_elements)
    _, _, num_prot_cls = build_atom_mapping(protein_elements)

    app.state.ligand_elements = ligand_elements
    app.state.protein_elements = protein_elements
    
    model = EquivariantFlowNet(
        hidden_dim=settings.hidden_dim,
        num_ligand_classes=num_lig_cls,
        num_protein_classes=num_prot_cls,
        num_layers=settings.num_layers,
        max_radius=settings.graph_radius,
        max_neighbors=settings.max_neighbors,
        num_rbf=settings.num_rbf
    ).to(device)

    if os.path.exists(settings.checkpoint_path):
        model.load_state_dict(torch.load(settings.checkpoint_path, map_location=device))
        print(f"✅ Чекпоинт загружен из {settings.checkpoint_path}")
    else:
        print(f"⚠️ ОШИБКА: Чекпоинт '{settings.checkpoint_path}' не найден. Модель инициализирована случайно!")

    model.eval()
    
    num_steps = settings.num_steps_solver
    solver = EulerSolver(model, num_steps=num_steps)

    app.state.solver = solver
    app.state.device = device

    yield

    app.state.solver = None
    torch.cuda.empty_cache()

settings_instance = get_settings()
app = FastAPI(title=settings_instance.app_title, version=settings_instance.app_version, lifespan=lifespan)

class GenerationResponse(BaseModel):
    sdf_content: str
    num_atoms: int
    message: str

@app.post("/predict", response_model=GenerationResponse)
async def predict(
    request: Request,
    file: UploadFile = File(...),
    center_x: Optional[float] = Form(None),
    center_y: Optional[float] = Form(None),
    center_z: Optional[float] = Form(None),
    num_ligand_atoms: Optional[int] = Form(None),
    settings: Settings = Depends(get_settings)
):
    if not file.filename.endswith('.pdb'):
        raise HTTPException(status_code=400, detail="Поддерживаются только .pdb файлы")

    content = await file.read()
    pdb_str = content.decode('utf-8')

    protein_mol = Chem.MolFromPDBBlock(pdb_str, sanitize=False)
    if protein_mol is None:
        raise HTTPException(status_code=400, detail="Невалидный PDB файл")

    protein_elements = request.app.state.protein_elements
    atom_map, unk_idx, _ = build_atom_mapping(protein_elements)

    protein_indices, protein_pos = process_molecule(protein_mol, atom_map, unk_idx)

    if center_x is not None and center_y is not None and center_z is not None:
        center = torch.tensor([[center_x, center_y, center_z]], dtype=torch.float32)
    else:
        max_auto = getattr(settings, "max_protein_atoms_auto_center", 50000)
        if protein_pos.size(0) > max_auto:
            raise HTTPException(
                status_code=400,
                detail=f"Автоцентрирование отключено для белков > {max_auto} атомов. Укажите координаты вручную."
            )
        min_coords, _ = torch.min(protein_pos, dim=0)
        max_coords, _ = torch.max(protein_pos, dim=0)
        center = ((min_coords + max_coords) / 2.0).unsqueeze(0)


    dists = torch.norm(protein_pos - center, dim=-1)

    pocket_radius = getattr(settings, "pocket_radius_angstrom", getattr(settings, "box_size", 20.0) / 2)
    pocket_mask = dists <= pocket_radius
    if pocket_mask.sum() > 0:
        protein_pos = protein_pos[pocket_mask]
        protein_indices = protein_indices[pocket_mask]
    else:
        raise HTTPException(status_code=400, detail="Не найдено атомов белка в пределах кармана.")
    
    device = request.app.state.device
    solver = request.app.state.solver
    ligand_elements = request.app.state.ligand_elements

    protein_pos_centered = (protein_pos - center).to(device)
    protein_indices = protein_indices.to(device)

    generated_pos, generated_types = solver.generate(
        protein_pos=protein_pos_centered, 
        protein_types=protein_indices,
        num_ligand_atoms=num_ligand_atoms,
        guidance_scale=getattr(settings, "guidance_scale", 1.0)
    )

    generated_pos = generated_pos + center.to(device)

    mol = reconstruct_molecule(generated_pos, generated_types, elements=ligand_elements)
    
    if mol is None:
        raise HTTPException(status_code=500, detail="Ошибка при реконструкции молекулы.")
    
    sdf_str = Chem.MolToMolBlock(mol)

    return {
        "sdf_content": sdf_str,
        "num_atoms": mol.GetNumAtoms(),
        "message": "Генерация завершена успешно!"
    }

if __name__ == "__main__":
    settings_instance = get_settings()
    uvicorn.run(app, host=settings_instance.host, port=settings_instance.port, reload=False)