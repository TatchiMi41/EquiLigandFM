import torch
from rdkit import Chem
from typing import List

from configs.service_config import Settings
from src.schemas.api import GenerationRequest, GenerationResult
from src.utils.atomic_features import process_molecule, build_atom_mapping
from src.utils.reconstruct import reconstruct_molecule
from src.utils.metrics import calculate_metrics
from src.inference.solver import EulerSolver
from src.oracles.vina import VinaOracle

class GenerationPipeline:
    def __init__(
            self,
            solver: EulerSolver,
            device: torch.device,
            settings: Settings,
            ligand_elements: List[int],
            protein_elements: List[int]
    ):
        self.solver = solver
        self.device = device
        self.settings = settings
        self.ligand_elements = ligand_elements
        self.protein_elements = protein_elements
        self.prot_atom_map, self.prot_unk_idx, _ = build_atom_mapping(self.protein_elements)
    
    def run(self, req: GenerationRequest, pdb_str: str) -> List[GenerationResult]:
        protein_mol = Chem.MolFromPDBBlock(pdb_str, sanitize=False)
        if protein_mol is None:
            raise ValueError("Невалидный PDB файл мишени.")

        protein_indices, protein_pos = process_molecule(protein_mol, self.prot_atom_map, self.prot_unk_idx)

        if req.center_x is not None and req.center_y is not None and req.center_z is not None:
            center = torch.tensor([[req.center_x, req.center_y, req.center_z]], dtype=torch.float32)
        else:
            max_auto = getattr(self.settings, "max_protein_atoms_auto_center", 50000)
            if protein_pos.size(0) > max_auto:
                raise ValueError(f"Автоцентрирование отключено для белков > {max_auto} атомов. Укажите координаты вручную.")
            min_coords, _ = torch.min(protein_pos, dim=0)
            max_coords, _ = torch.max(protein_pos, dim=0)
            center = ((min_coords + max_coords) / 2.0).unsqueeze(0)

        dists = torch.norm(protein_pos - center, dim=-1)
        pocket_radius = getattr(self.settings, "pocket_radius_angstrom", 10.0)
        pocket_mask = dists <= pocket_radius

        if pocket_mask.sum() == 0:
            raise ValueError("Не найдено атомов белка в пределах кармана.")
        
        pocket_pos = protein_pos[pocket_mask]
        pocket_indices = protein_indices[pocket_mask]

        pocket_center = pocket_pos.mean(dim=0, keepdim=True)
        # Центрируем карман относительно ЕГО СОБСТВЕННОГО центра
        pocket_pos_centered = (pocket_pos - pocket_center).to(self.device)
        pocket_indices = pocket_indices.to(self.device)

        center_coords = center.squeeze(0).tolist()
        vina_oracle = VinaOracle(
            receptor_pdb_str=pdb_str,
            center=center_coords,
            box_size=pocket_radius * 1.5
        )

        results: List[GenerationResult] = []
        max_attempts = req.max_attempts if req.reject_sampling else 1

        for batch_idx in range(req.batch_size):
            print(f"\n--- ГЕНЕРАЦИЯ МОЛЕКУЛЫ {batch_idx + 1}/{req.batch_size} ---")
            attempts = 0
            while attempts < max_attempts:
                attempts += 1
                try:
                    gen_pos, gen_types = self.solver.generate(
                        protein_pos=pocket_pos_centered,
                        protein_types=pocket_indices,
                        num_ligand_atoms=req.num_ligand_atoms,
                        guidance_scale=req.guidance_scale,
                        temperature=req.temperature,
                        ode_steps=req.ode_steps
                    )

                    gen_pos = gen_pos + pocket_center.to(self.device)

                    mol = reconstruct_molecule(
                        pos=gen_pos,
                        atom_types_indices=gen_types,
                        elements=self.ligand_elements,
                        use_uff=req.use_uff,
                        soft_valence=req.soft_valence
                    )

                    if mol is None:
                        print(f"[{attempts}/{max_attempts}] Отбраковано: Сбой реконструкции RDKit (развалилась валентность).")
                        continue

                    metrics = calculate_metrics(mol, vina_oracle=None)

                    passed_fast_filters = True
                    if req.reject_sampling:
                        if metrics.get("QED", 0.0) < req.qed_threshold:
                            print(f"[{attempts}/{max_attempts}] Отбраковано: QED ({metrics.get('QED', 0)}) < {req.qed_threshold}")
                            passed_fast_filters = False
                        
                        elif metrics.get("SA", 10.0) > req.sa_threshold and metrics.get("SA", 10.0) != 0:
                            print(f"[{attempts}/{max_attempts}] Отбраковано: SA ({metrics.get('SA', 10)}) > {req.sa_threshold}")
                            passed_fast_filters = False
                        
                        elif metrics.get("Lipinski", 4) > req.lipinski_max:
                            print(f"[{attempts}/{max_attempts}] Отбраковано: Нарушения Липински ({metrics.get('Lipinski', 4)}) > {req.lipinski_max}")
                            passed_fast_filters = False
                        
                        elif req.use_posebusters and not metrics.get("PoseBusters", True):
                            print(f"[{attempts}/{max_attempts}] Отбраковано: Провалила проверку PoseBusters (плохая 3D-геометрия).")
                            passed_fast_filters = False
                    
                    if not passed_fast_filters:
                        continue

                    if vina_oracle is not None:
                        try:
                            score = vina_oracle.score(mol)
                            metrics["Vina"] = score if score is not None else "N/A"
                        except Exception:
                            metrics["Vina"] = "N/A"

                    if req.reject_sampling:
                        vina_score = metrics.get("Vina", "N/A")
                        if isinstance(vina_score, (float, int)):
                            if vina_score > req.vina_threshold:
                                print(f"[{attempts}/{max_attempts}] Отбраковано: Vina Score ({vina_score}) хуже {req.vina_threshold}")
                                continue
                        else:
                            print(f"[{attempts}/{max_attempts}] Отбраковано: Vina Score = N/A (Стерический Clash с белком).")
                            continue
                    
                    try:
                        sdf_str = Chem.MolToMolBlock(mol)
                    except Exception as e:
                        print(f"[{attempts}/{max_attempts}] Отбраковано: Ошибка записи SDF ({e})")
                        continue

                    print(f"[{attempts}/{max_attempts}] УСПЕХ! Пройдены все фильтры. Vina: {metrics.get('Vina')}, QED: {metrics.get('QED')}")
                    
                    results.append(GenerationResult(
                        sdf_content=sdf_str,
                        num_atoms=mol.GetNumAtoms(),
                        metrics=metrics
                    ))
                    break

                except Exception as e:
                    print(f"[{attempts}/{max_attempts}] Внутренняя ошибка генерации: {e}")
                    continue

        return results