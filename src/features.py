"""Feature engineering for lipids and nanoparticles.

- `compute_molecular_descriptors(smiles)` uses RDKit to compute descriptors for lipids.
- `nanoparticle_features(record)` constructs NP-level physicochemical descriptors (size, zeta, PEG fraction, helper lipid ratios).
"""
from typing import Dict, Any


def compute_molecular_descriptors(smiles: str) -> Dict[str, float]:
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
    except Exception:
        # RDKit not available; return empty placeholder
        return {"rdkit_available": 0}

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"valid": 0}

    descs = {
        "MolWt": Descriptors.MolWt(mol),
        "TPSA": Descriptors.TPSA(mol),
        "NumHDonors": Descriptors.NumHDonors(mol),
        "NumHAcceptors": Descriptors.NumHAcceptors(mol),
        "MolLogP": Descriptors.MolLogP(mol),
    }
    return descs


def nanoparticle_features(record: Dict[str, Any]) -> Dict[str, float]:
    """Construct simple NP descriptors from an experiment record.

    Expected fields in `record`: `size_nm`, `zeta_mV`, `peg_mol_percent`, `lipid_ratios`.
    """
    size = float(record.get('size_nm', 0.0) or 0.0)
    zeta = float(record.get('zeta_mV', 0.0) or 0.0)
    peg = float(record.get('peg_mol_percent', 0.0) or 0.0)
    helper_ratio = 0.0
    lr = record.get('lipid_ratios')
    if isinstance(lr, dict):
        helper_ratio = float(lr.get('helper', 0.0) or 0.0)

    return {
        'size_nm': size,
        'zeta_mV': zeta,
        'peg_mol_percent': peg,
        'helper_ratio': helper_ratio,
    }
