import torch
import numpy as np
from rdkit import Chem
from rdkit.Geometry import Point3D

try:
    from rdkit.Chem import rdDetermineBonds
except ImportError:
    rdDetermineBonds = None

def reconstruct_molecule(pos: torch.Tensor, atom_types_indices: torch.Tensor, elements: list) -> Chem.Mol:
    pos_np = pos.detach().cpu().numpy()
    types_np = atom_types_indices.detach().cpu().numpy()

    mol = Chem.RWMol()
    pt = Chem.GetPeriodicTable()

    for type_idx in types_np:
        if type_idx < len(elements):
            element_num = int(elements[type_idx])
        else:
            element_num = 6  # Fallback на Углерод (C)
        mol.AddAtom(Chem.Atom(element_num))

    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, (x, y, z) in enumerate(pos_np):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    mol.AddConformer(conf)

    bonds_determined = False
    if rdDetermineBonds is not None:
        mol_copy = Chem.RWMol(mol)
        try:
            rdDetermineBonds.DetermineBonds(mol_copy, charge=0)
            mol = mol_copy
            bonds_determined = True
        except Exception:
            pass

    if not bonds_determined or mol.GetNumBonds() == 0:
        MAX_VALENCE = {'C': 4, 'N': 3, 'O': 2, 'S': 6, 'P': 5, 'F': 1, 'Cl': 1, 'Br': 1, 'I': 1}
        current_valence = {i: 0 for i in range(mol.GetNumAtoms())}

        edges = []
        for i in range(mol.GetNumAtoms()):
            for j in range(i + 1, mol.GetNumAtoms()):
                dist = np.linalg.norm(pos_np[i] - pos_np[j])
                rad_i = pt.GetRcovalent(mol.GetAtomWithIdx(i).GetAtomicNum())
                rad_j = pt.GetRcovalent(mol.GetAtomWithIdx(j).GetAtomicNum())
                
                if 0.4 < dist < (rad_i + rad_j) * 1.25:
                    edges.append((dist, i, j))
        edges.sort(key=lambda x: x[0])

        for dist, i, j in edges:
            sym_i = mol.GetAtomWithIdx(i).GetSymbol()
            sym_j = mol.GetAtomWithIdx(j).GetSymbol()

            if current_valence[i] < MAX_VALENCE.get(sym_i, 4) and current_valence[j] < MAX_VALENCE.get(sym_j, 4):
                if not mol.GetBondBetweenAtoms(i, j):
                    mol.AddBond(i, j, Chem.BondType.SINGLE)
                    current_valence[i] += 1
                    current_valence[j] += 1

    return mol.GetMol()