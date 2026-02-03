"""Seed priors extraction from patent/paper literature.

This module provides utilities to:
- Parse and extract LNP formulations from patent PDFs or plain text
- Load known seed priors (Moderna, Acuitas, Arbutus, etc.)
- Construct feature vectors from patent-derived formulations

Legal notice: This extraction is for research/educational purposes only.
Commercial use of patented information requires proper licensing.
"""
import re
from typing import Dict, List, Any
import pandas as pd
import json


# Known ionizable lipids from major patent holders (simplified SMILES or aliases)
IONIZABLE_LIPIDS = {
    "SM-102": {"org": "Acuitas", "class": "ionizable", "key_feature": "branched_tail"},
    "DLin-MC3-DMA": {"org": "Arbutus", "class": "ionizable", "key_feature": "secondary_amine"},
    "Proprietary-1": {"org": "Moderna", "class": "ionizable", "key_feature": "multicationic"},
}

# Structural lipid libraries
STRUCTURAL_LIPIDS = {
    "DSPC": {"org": "common", "abbr": "distearoylphosphatidylcholine"},
    "DOPC": {"org": "common", "abbr": "dioleoylphosphatidylcholine"},
}

# PEGylated lipid variants
PEG_LIPIDS = {
    "PEG-Lipid-2000": {"org": "proprietary", "MW": 2000},
}


def extract_formulation_from_text(text: str) -> Dict[str, Any]:
    """Parse patent/paper text snippet to extract LNP formulation data.

    Uses regex patterns to identify:
    - Ionizable lipid mentions
    - Ratios (e.g., 50:38.5:10:1.5)
    - Particle sizes, zeta potentials
    """
    result = {
        "ionizable_lipids": [],
        "structural_lipids": [],
        "peg_lipids": [],
        "molar_ratios": None,
        "size_nm": None,
        "zeta_mV": None,
    }

    # Search for known lipid mentions
    for lipid_name in IONIZABLE_LIPIDS.keys():
        if lipid_name.lower() in text.lower():
            result["ionizable_lipids"].append(lipid_name)

    for lipid_name in STRUCTURAL_LIPIDS.keys():
        if lipid_name.lower() in text.lower():
            result["structural_lipids"].append(lipid_name)

    for lipid_name in PEG_LIPIDS.keys():
        if lipid_name.lower() in text.lower():
            result["peg_lipids"].append(lipid_name)

    # Extract molar ratios (pattern: digit:digit:digit:digit)
    ratio_match = re.search(r'(\d+(?:\.\d+)?):(\d+(?:\.\d+)?):(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)', text)
    if ratio_match:
        result["molar_ratios"] = [float(x) for x in ratio_match.groups()]

    # Extract size (nm)
    size_match = re.search(r'(\d+(?:\.\d+)?)\s*(?:nm|nanometer)', text, re.IGNORECASE)
    if size_match:
        result["size_nm"] = float(size_match.group(1))

    # Extract zeta potential (mV)
    zeta_match = re.search(r'([+-]?\d+(?:\.\d+)?)\s*(?:mV|millivolt)', text, re.IGNORECASE)
    if zeta_match:
        result["zeta_mV"] = float(zeta_match.group(1))

    return result


def load_seed_priors_csv(path: str) -> pd.DataFrame:
    """Load seed priors from CSV (expected columns: lipid_combo, molar_ratios, size_nm, efficacy, toxicity, specificity)."""
    return pd.read_csv(path)


def acuitas_seed_priors() -> List[Dict[str, Any]]:
    """Return known Acuitas LNP formulations (from patent literature).

    These are simplified representations for research purposes.
    """
    return [
        {
            "name": "Acuitas-SM102-Base",
            "ionizable_lipid": "SM-102",
            "structural_lipid": "DSPC",
            "peg_lipid": "PEG-Lipid-2000",
            "molar_ratio": [50, 38.5, 10, 1.5],  # ionizable:structural:cholesterol:peg
            "size_nm": 85.0,
            "zeta_mV": 5.0,
        }
    ]


def moderna_seed_priors() -> List[Dict[str, Any]]:
    """Return known Moderna LNP formulations (from patent literature)."""
    return [
        {
            "name": "Moderna-Prop1",
            "ionizable_lipid": "Proprietary-1",
            "structural_lipid": "DOPC",
            "peg_lipid": "PEG-Lipid-2000",
            "molar_ratio": [60, 20, 15, 5],
            "size_nm": 95.0,
            "zeta_mV": 3.0,
        }
    ]


def arbutus_seed_priors() -> List[Dict[str, Any]]:
    """Return known Arbutus LNP formulations (from patent literature)."""
    return [
        {
            "name": "Arbutus-DLin-MC3-DMA",
            "ionizable_lipid": "DLin-MC3-DMA",
            "structural_lipid": "DOPC",
            "peg_lipid": "PEG-Lipid-2000",
            "molar_ratio": [50, 38.5, 10, 1.5],
            "size_nm": 75.0,
            "zeta_mV": 8.0,
        }
    ]


def compile_seed_priors() -> pd.DataFrame:
    """Compile all known seed priors into a single DataFrame."""
    priors = []
    for source_fn in [acuitas_seed_priors, moderna_seed_priors, arbutus_seed_priors]:
        priors.extend(source_fn())
    return pd.DataFrame(priors)
