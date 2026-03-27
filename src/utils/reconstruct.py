import torch
import numpy as np
from rdkit import Chem
from rdkit import rdBase
from rdkit.Geometry import Point3D
from typing import List, Optional

try:
    from rdkit.Chem import rdDetermineBonds
except ImportError:
    rdDetermineBonds = None

try:
    from rdkit.Chem import rdForceFieldHelpers
except ImportError:
    rdForceFieldHelpers = None

def reconstruct_molecule(
        pos: torch.Tensor,
        atom_types_indices: torch.Tensor,
        elements: List[int],
        use_uff: bool = True,
        soft_valence: bool = False
) -> Optional[Chem.Mol]:
    
    blocker = rdBase.BlockLogs()
    try:
        pos_np = pos.detach().cpu().numpy()
        types_np = atom_types_indices.detach().cpu().numpy()

        mol = Chem.RWMol()
        pt = Chem.GetPeriodicTable()

        for type_idx in types_np:
            idx = int(type_idx)
            if idx < len(elements):
                element_num = int(elements[idx])
            else:
                element_num = 6
            mol.AddAtom(Chem.Atom(element_num))

        if mol.GetNumAtoms() == 0:
            return None

        conf = Chem.Conformer(mol.GetNumAtoms())
        for i, (x, y, z) in enumerate(pos_np):
            conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
        mol.AddConformer(conf)

        bonds_determined = False
        
        if rdDetermineBonds is not None and not soft_valence:
            try:
                mol_copy = Chem.RWMol(mol)
                rdDetermineBonds.DetermineBonds(mol_copy, charge=0)
                mol = mol_copy
                bonds_determined = True
            except Exception:
                pass

        if not bonds_determined:
            MAX_VALENCE = {1:1, 6: 4, 7: 3, 8: 2, 9: 1, 15: 5, 16: 6, 17: 1, 35: 1, 53: 1}
            current_valence = {i: 0 for i in range(mol.GetNumAtoms())}
            edges = []

            for i in range(mol.GetNumAtoms()):
                for j in range(i + 1, mol.GetNumAtoms()):
                    dist = float(np.linalg.norm(pos_np[i] - pos_np[j]))
                    rad_i = pt.GetRcovalent(mol.GetAtomWithIdx(i).GetAtomicNum())
                    rad_j = pt.GetRcovalent(mol.GetAtomWithIdx(j).GetAtomicNum())
                    
                    margin = 0.25 if soft_valence else 0.15
                    max_dist = rad_i + rad_j + margin
                    
                    if 0.4 < dist < max_dist:
                        edges.append((dist, i, j))

            edges.sort(key=lambda x: x[0])

            for dist, i, j in edges:
                atom_i_num = mol.GetAtomWithIdx(i).GetAtomicNum()
                atom_j_num = mol.GetAtomWithIdx(j).GetAtomicNum()
                
                val_i = MAX_VALENCE.get(atom_i_num, 4)
                val_j = MAX_VALENCE.get(atom_j_num, 4)

                if current_valence[i] < val_i and current_valence[j] < val_j:
                    if not mol.GetBondBetweenAtoms(i, j):
                        mol.AddBond(i, j, Chem.rdchem.BondType.SINGLE)
                        current_valence[i] += 1
                        current_valence[j] += 1

        try:
            frags = Chem.GetMolFrags(mol, asMols=False)
            if frags and len(frags) > 1:
                largest_frag_indices = max(frags, key=len)
                atoms_to_remove = [i for i in range(mol.GetNumAtoms()) if i not in largest_frag_indices]
                for idx in sorted(atoms_to_remove, reverse=True):
                    mol.RemoveAtom(idx)
        except Exception:
            pass

        sanitize_flags = Chem.SANITIZE_ALL
        if soft_valence:
            sanitize_flags = Chem.SANITIZE_ALL ^ Chem.SANITIZE_PROPERTIES
            
        try:
            Chem.SanitizeMol(mol, sanitizeOps=sanitize_flags)
        except Exception:
            if not soft_valence:
                return None
        
        if use_uff and rdForceFieldHelpers is not None and mol.GetNumAtoms() > 0:
            try:
                mol_h = Chem.AddHs(mol, addCoords=True)
                if rdForceFieldHelpers.MMFFHasAllMoleculeParams(mol_h):
                    rdForceFieldHelpers.MMFFOptimizeMolecule(mol_h, maxIters=1000, nonBondedThresh=100.0)
                    mol = Chem.RemoveHs(mol_h)
                elif rdForceFieldHelpers.UFFHasAllMoleculeParams(mol_h):
                    rdForceFieldHelpers.UFFOptimizeMolecule(mol_h, maxIters=1000)
                    mol = Chem.RemoveHs(mol_h)
                else:
                    rdForceFieldHelpers.UFFOptimizeMolecule(mol, maxIters=1000)
            except Exception:
                pass

        if hasattr(mol, "GetMol"):
            return mol.GetMol()
        return mol

    except Exception as e:
        print(f"Сбой реконструкции молекулы: {e}")
        return None
    finally:
        del blocker