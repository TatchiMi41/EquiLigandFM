import os
import uvicorn
import torch
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Request

from configs.service_config import get_settings, Settings
from src.utils.atomic_features import build_atom_mapping
from src.model_core.flow_model import EquivariantFlowNet
from src.inference.solver import EulerSolver

from src.schemas.api import GenerationRequest, GenerationResponse, get_generation_request
from src.services.generation_pipeline import GenerationPipeline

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
        checkpoint = torch.load(settings.checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"Чекпоинт загружен из {settings.checkpoint_path}")
    else:
        print(f"ОШИБКА: Чекпоинт '{settings.checkpoint_path}' не найден. Модель инициализирована случайно!")

    model.eval()
    
    solver = EulerSolver(model, num_steps=settings.num_steps_solver)

    app.state.pipeline = GenerationPipeline(
        solver=solver,
        device=device,
        settings=settings,
        ligand_elements=ligand_elements,
        protein_elements=protein_elements
    )

    yield

    app.state.pipeline = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def get_pipeline(request: Request) -> GenerationPipeline:
    return request.app.state.pipeline

settings_instance = get_settings()
app = FastAPI(title=settings_instance.app_title, version=settings_instance.app_version, lifespan=lifespan)

@app.post("/predict", response_model=GenerationResponse)
async def predict(
    file: UploadFile = File(...),
    gen_req: GenerationRequest = Depends(get_generation_request),
    pipeline: GenerationPipeline = Depends(get_pipeline)
) -> GenerationResponse:
    if not file.filename.endswith('.pdb'):
        raise HTTPException(status_code=400, detail="Поддерживаются только .pdb файлы")
    
    try:
         content = await file.read()
         pdb_str = content.decode('utf-8')
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ошибка при чтении файла: {str(e)}")

    try:
        results = pipeline.run(req=gen_req, pdb_str=pdb_str)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Внутренняя ошибка генерации: {str(e)}")

    if not results:
        message = "Не удалось сгенерировать молекулы, проходящие фильтры (Reject Sampling)."
    else:
        message = f"Успешно сгенерировано {len(results)} молекул."

    return GenerationResponse(results=results, message=message)

if __name__ == "__main__":
    uvicorn.run(app, host=settings_instance.host, port=settings_instance.port, reload=False)