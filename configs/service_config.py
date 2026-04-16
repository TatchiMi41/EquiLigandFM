from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache

class Settings(BaseSettings):
    app_title: str = "EquiLigandFM API"
    app_version: str = "0.1.0"
    host: str = "0.0.0.0"
    port: int = 8000

    preferred_device: str = "cuda"

    hidden_dim: int = 128
    num_layers: int = 6
    graph_radius: float = 12.0
    max_neighbors: int = 1000
    protein_atoms: list = ["C", "N", "O", "S"]
    ligand_atoms: list = ["6", "7", "8", "9", "15", "16", "17", "35", "53"]
    num_rbf: int = 128

    checkpoint_path: str = "checkpoints/best_model.pt"
    num_steps_solver: int = 50
    guidance_scale: float = 1.0

    max_protein_atoms_auto_center: int = 1000
    pocket_radius_angstrom: float = 20.0

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

@lru_cache()
def get_settings() -> Settings:
    return Settings()