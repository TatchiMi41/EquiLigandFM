import torch
from rdkit import Chem

def build_atom_mapping(elements_list: list):
    atom_map = {element: idx for idx, element in enumerate(elements_list)}
    unk_index = len(elements_list)
    num_classes = len(elements_list) + 1  # +1 for UNK

    return atom_map, unk_index, num_classes

def get_atom_index(atom_key, atom_map: dict, unk_idx: int) -> int:
    return atom_map.get(atom_key, unk_idx)

def process_molecule(mol: Chem.Mol, atom_map: dict, unk_idx: int) -> torch.Tensor:
    indices = []
    coords = []
    
    conf = mol.GetConformer()

    for i, atom in enumerate(mol.GetAtoms()):
        atomic_num = atom.GetAtomicNum()
        idx = atom_map.get(atomic_num, unk_idx)
        indices.append(idx)

        pos = conf.GetAtomPosition(i)
        coords.append([pos.x, pos.y, pos.z])
    
    x_indices = torch.tensor(indices, dtype=torch.long)
    x_coords = torch.tensor(coords, dtype=torch.float32)

    return x_indices, x_coords

def center_complex(ligand_pos: torch.Tensor, protein_pos: torch.Tensor):
    center = protein_pos.mean(dim=0, keepdim=True)

    centered_protein = protein_pos - center
    centered_ligand = ligand_pos - center

    return centered_ligand, centered_protein