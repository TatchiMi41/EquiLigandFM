from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from fastapi import Form

class GenerationRequest(BaseModel):
    center_x: Optional[float] = None
    center_y: Optional[float] = None
    center_z: Optional[float] = None
    num_ligand_atoms: Optional[int] = None

    batch_size: int = Field(default=1, ge=1, le=1000)
    ode_steps: int = Field(default=50, ge=10, le=150)
    guidance_scale: float = Field(default=1.0, ge=0.0)
    temperature: float = Field(default=1.0, gt=0.0)

    use_uff: bool = Field(default=True)
    soft_valence: bool = Field(default=False)

    reject_sampling: bool = Field(default=False)
    max_attempts: int = Field(default=10, ge=1)

    use_posebusters: bool = Field(default=False)
    vina_threshold: float = Field(default=-7.0, le=0.0)
    qed_threshold: float = Field(default=0.4)
    sa_threshold: float = Field(default=4.0)
    lipinski_max: int = Field(default=1, ge=0)


class GenerationResult(BaseModel):
    sdf_content: str
    num_atoms: int
    metrics: Dict[str, Any]


class GenerationResponse(BaseModel):
    results: List[GenerationResult]
    message: str


def get_generation_request(
        center_x: Optional[float] = Form(None),
        center_y: Optional[float] = Form(None),
        center_z: Optional[float] = Form(None),
        num_ligand_atoms: Optional[int] = Form(None),
        batch_size: int = Form(1),
        ode_steps: int = Form(50),
        guidance_scale: float = Form(1.0),
        temperature: float = Form(1.0),
        use_uff: bool = Form(True),
        soft_valence: bool = Form(False),
        reject_sampling: bool = Form(False),
        max_attempts: int = Form(10),
        use_posebusters: bool = Form(False),
        vina_threshold: float = Form(-7.0),
        qed_threshold: float = Form(0.4),
        sa_threshold: float = Form(4.0),
        lipinski_max: int = Form(1),
) -> GenerationRequest:
    return GenerationRequest(
        center_x=center_x,
        center_y=center_y,
        center_z=center_z,
        num_ligand_atoms=num_ligand_atoms,
        batch_size=batch_size,
        ode_steps=ode_steps,
        guidance_scale=guidance_scale,
        temperature=temperature,
        use_uff=use_uff,
        soft_valence=soft_valence,
        reject_sampling=reject_sampling,
        max_attempts=max_attempts,
        use_posebusters=use_posebusters,
        vina_threshold=vina_threshold,
        qed_threshold=qed_threshold,
        sa_threshold=sa_threshold,
        lipinski_max=lipinski_max
    )