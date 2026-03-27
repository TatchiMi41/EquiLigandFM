import sys
import os
import warnings
from rdkit import Chem
from rdkit.Chem import Descriptors, QED, rdMolDescriptors
from typing import Dict, Any, Optional

from src.oracles.vina import VinaOracle

try:
    from rdkit.Chem import RDConfig
    sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
    import sascorer
    HAS_SASCORER = True
except ImportError:
    HAS_SASCORER = False

try:
    from posebusters import PoseBusters
    HAS_POSEBUSTERS = True
except ImportError:
    HAS_POSEBUSTERS = False

_pb_instance = None
def get_pb_instance():
    global _pb_instance
    if HAS_POSEBUSTERS and _pb_instance is None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _pb_instance = PoseBusters(config="mol_fast")
        except Exception:
            pass
    return _pb_instance

def calculate_metrics(mol: Chem.Mol, vina_oracle: Optional[VinaOracle] = None) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {
        "QED": 0.0,
        "SA": 10.0,
        "Lipinski": 4,
        "Vina": "N/A",
        "PoseBusters": True
    }

    if mol is None:
        metrics["PoseBusters"] = False
        return metrics
    
    try:
        metrics["QED"] = round(float(QED.qed(mol)), 3)
    except Exception:
        pass

    if HAS_SASCORER:
        try:
            metrics["SA"] = round(float(sascorer.calculateScore(mol)), 3)
        except Exception:
            pass

    try:
        hbd = rdMolDescriptors.CalcNumHBD(mol)
        hba = rdMolDescriptors.CalcNumHBA(mol)
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)

        violations = 0
        if hbd > 5: violations += 1
        if hba > 10: violations += 1
        if mw > 500: violations += 1
        if logp > 5: violations += 1
        metrics["Lipinski"] = violations
    except Exception:
        pass

    if HAS_POSEBUSTERS:
        try:
            pb = get_pb_instance()
            if pb is not None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    df = pb.bust([mol])
                    if not df.empty:
                        bool_cols = df.select_dtypes(include=bool).columns
                        if len(bool_cols) > 0:
                            metrics["PoseBusters"] = bool(df[bool_cols].iloc[0].all())
        except Exception:
            metrics["PoseBusters"] = False

    try:
        ri = mol.GetRingInfo()
        triangles = sum(1 for ring in ri.AtomRings() if len(ring) == 3)
        squares = sum(1 for ring in ri.AtomRings() if len(ring) == 4)
        
        if triangles > 0 or squares > 1:
            metrics["PoseBusters"] = False
    except Exception:
        pass

    if vina_oracle is not None:
        try:
            score = vina_oracle.score(mol)
            if score is not None:
                metrics["Vina"] = score
        except Exception:
            pass

    return metrics