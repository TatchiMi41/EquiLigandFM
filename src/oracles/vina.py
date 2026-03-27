import os
import tempfile
import warnings
from typing import Optional, List
from rdkit import Chem

try:
    from vina import Vina
    from meeko import MoleculePreparation
    try:
        from meeko import PDBQTWriterLegacy
    except ImportError:
        PDBQTWriterLegacy = None
    HAS_VINA = True
except ImportError:
    HAS_VINA = False

class VinaOracle:
    def __init__(self, receptor_pdb_str: str, center: List[float], box_size: float = 20.0):
        self.receptor_pdb_str = receptor_pdb_str
        self.center = center
        self.box_size = box_size

    def _prepare_receptor_pdbqt(self, pdb_str: str) -> str:
        lines = []
        for line in pdb_str.splitlines():
            if line.startswith("ATOM") or line.startswith("HETATM"):
                element = line[76:78].strip()
                if not element:
                    element = line[12:16].strip()[0]
                line_70 = line.ljust(70)[:70]
                lines.append(f"{line_70}  0.00  {element.ljust(2)}")
            elif line.startswith("TER") or line.startswith("END"):
                lines.append(line)
        return "\n".join(lines)
    
    def score(self, mol: Chem.Mol) -> Optional[float]:
        if not HAS_VINA or mol is None or mol.GetNumAtoms() == 0:
            return None
        
        try:
            mol_copy = Chem.Mol(mol)
            
            try:
                mol_h = Chem.AddHs(mol_copy, addCoords=True)
                Chem.SanitizeMol(mol_h)
            except Exception:
                mol_h = mol_copy

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                prep = MoleculePreparation()
                try:
                    if PDBQTWriterLegacy is not None:
                        setups = prep.prepare(mol_h)
                        if not setups:
                            return None
                        res = PDBQTWriterLegacy.write_string(setups[0])
                        ligand_pdbqt = res[0] if isinstance(res, tuple) else res
                    else:
                        prep.prepare(mol_h)
                        ligand_pdbqt = prep.write_pdbqt_string()
                except Exception:
                    return None

            if not ligand_pdbqt or not isinstance(ligand_pdbqt, str) or not ligand_pdbqt.strip():
                return None
            if "ATOM" not in ligand_pdbqt and "HETATM" not in ligand_pdbqt:
                return None

            receptor_pdbqt = self._prepare_receptor_pdbqt(self.receptor_pdb_str)
            if not receptor_pdbqt or not receptor_pdbqt.strip():
                return None

            with tempfile.TemporaryDirectory() as tmpdir:
                lig_path = os.path.join(tmpdir, "ligand.pdbqt")
                rec_path = os.path.join(tmpdir, "receptor.pdbqt")

                with open(lig_path, "w") as f:
                    f.write(ligand_pdbqt)
                with open(rec_path, "w") as f:
                    f.write(receptor_pdbqt)

                try:
                    v = Vina(sf_name="vina")
                    v.set_receptor(rec_path)
                    v.set_ligand_from_file(lig_path)
                    v.compute_vina_maps(center=self.center, box_size=[self.box_size, self.box_size, self.box_size])

                    v.optimize()
                    
                    energy = v.score()
                    return round(float(energy[0]), 3)
                except Exception:
                    return None
        
        except Exception:
            return None