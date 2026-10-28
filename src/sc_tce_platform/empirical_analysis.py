"""Pure Empirical Data Curation, Statistical Quantile Analysis, SHAP Pattern Mining & SC Screening.

Strictly analyzes ONLY existing experimental records from:
1. `data/raw/LNP_ATLAS.csv` (Literature wet-lab records with DOI)
2. `data/raw/LNPDB.csv` (High-throughput experimental records with PMID)

Principles enforced:
- Zero synthetic rows and zero guessed/imputed values (missing fields stay `np.nan`).
- Chemical descriptors for `LNP_ATLAS.csv` are computed directly via RDKit from the CSV's SMILES columns.
- Statistical distributions, group medians, univariate Spearman correlations, and Tree-SHAP feature
  attributions are computed strictly on non-null measured records.
- Subcutaneous (SC) candidate formulation screening filters real experimental records directly from
  `LNP_ATLAS.csv` and `LNPDB.csv` using transparent, measurable physical and biological criteria.
"""
import os
import re
from typing import Dict, Any, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
import shap
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

RDLogger.DisableLog("rdApp.*")


def parse_numeric_value(val: Any) -> float:
    """Extract primary float from strings like '71.48 ± 4.33' or '~ 80'. Returns np.nan if absent."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "n/a", "nd", "not reported", "-"}:
        return np.nan
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else np.nan


def disambiguate_atlas_molar_ratios(ratio_str: Any, paper_doi: Any = "") -> Optional[Tuple[float, float, float, float]]:
    """Parse 4-component molar ratio strings in LNP_ATLAS into normalized (IL, HL, Chol, PEG) mol%.

    In LNP_ATLAS, each publication uses a consistent 4-component order:
    - Order 1 (`IL : PEG : Chol : HL`, matching the 4 CSV lipid columns), e.g., `50:1.5:38.5:10`
    - Order 2 (`IL : HL : Chol : PEG`), e.g., `50:10:38.5:1.5`, `35:16:46.5:2.5`, or the PEG-sweep
      series `50:10:38.5:1.5 -> 50:10:38.5:50` in `10.1016/j.ijpharm.2023.123050`
    - Order 3 (`IL : Chol : HL : PEG`), e.g., `50:38.5:10:1.5` or `35:46.5:16:2.5`
    """
    if pd.isna(ratio_str):
        return None
    s = str(ratio_str).strip()
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
    if len(nums) != 4:
        return None
    total = sum(nums)
    if total <= 0:
        return None
    norm = [x / total * 100.0 for x in nums]
    doi_s = "" if pd.isna(paper_doi) else str(paper_doi).strip()

    # Papers with explicit IL : HL : Chol : PEG order where PEG or Chol is swept across wide ranges
    if (
        "10.1016/j.ijpharm.2023.123050" in doi_s
        or "10.1038/mtna.2014.61" in doi_s
        or "10.1038/nbt.1602" in doi_s
        or (nums[0], nums[1], nums[2]) in {(50.0, 10.0, 38.5), (35.0, 16.0, 46.5), (51.0, 10.0, 39.0)}
    ):
        return (norm[0], norm[1], norm[2], norm[3])

    # Papers with explicit IL : PEG : Chol : HL order where PEG or Chol is swept across wide ranges
    if any(
        k in doi_s
        for k in [
            "10.1039/d0bm01609h",
            "10.1021/acs.jpcb.5b02891",
            "10.1021/acsnano.8b01516",
            "10.1038/s41467-024-50093-7",
            "10.1016/j.bbamem.2005.02.001",
        ]
    ):
        return (norm[0], norm[3], norm[2], norm[1])

    il_pct = norm[0]
    rest = norm[1:]  # 3 remaining components: HL, Chol, PEG in some order
    peg_idx = int(np.argmin(rest))
    peg_pct = rest[peg_idx]
    others = [rest[i] for i in range(3) if i != peg_idx]

    # In LNP_ATLAS, if peg_idx == 0 (format IL : PEG : Chol : HL), rest[1] is Chol and rest[2] is HL.
    if peg_idx == 0:
        chol_pct, hl_pct = others[0], others[1]
    elif peg_idx == 2:
        # Format is either IL : HL : Chol : PEG or IL : Chol : HL : PEG
        if others[0] > others[1] and others[0] >= 25.0 and others[1] <= 22.0:
            chol_pct, hl_pct = others[0], others[1]
        else:
            hl_pct, chol_pct = others[0], others[1]
    else:
        hl_pct, chol_pct = others[0], others[1]

    return (il_pct, hl_pct, chol_pct, peg_pct)


def parse_atlas_synthesis_and_route(
    synthesis_info: Any, bioactivity_profile: Any
) -> Dict[str, Any]:
    """Extract only explicitly reported synthesis parameters and administration route from LNP_ATLAS text.

    Does NOT guess or fill default numbers when a parameter is not stated in the text.
    """
    syn_text = "" if pd.isna(synthesis_info) else str(synthesis_info)
    bio_text = "" if pd.isna(bioactivity_profile) else str(bioactivity_profile)
    combined = f"{syn_text} {bio_text}".lower()

    # 1. Mixing method (explicitly stated in synthesis_info)
    if any(k in syn_text.lower() for k in ["microfluidic", "nanoassemblr", "staggered herringbone", "t-junction", "chip"]):
        mixing_label = "微流控混合 (Microfluidic)"
        is_microfluidic = 1.0
    elif any(k in syn_text.lower() for k in ["hand", "pipet", "vortex", "manual", "ethanol injection", "extrusion", "thin-film"]):
        mixing_label = "手工/移液/薄膜法 (Manual/Batch)"
        is_microfluidic = 0.0
    else:
        mixing_label = "未明确标注 (Not Specified)"
        is_microfluidic = np.nan

    # 2. Explicitly reported N/P ratio (if absent, remains np.nan)
    np_ratio = np.nan
    m_np = re.search(
        r"(?:n/p|n:p|nitrogen[- ]to[- ]phosphate)[^0-9]{0,20}(\d+(?:\.\d+)?)",
        combined,
    )
    if m_np:
        val = float(m_np.group(1))
        if 1.0 <= val <= 50.0:
            np_ratio = val

    # 3. Explicitly reported Flow Rate Ratio (FRR aq:org, if absent remains np.nan)
    frr_aq_to_org = np.nan
    m_frr = re.search(r"(\d+(?:\.\d+)?)\s*:\s*1\s*(?:v/v|aq|volume|flow|aqueous)", combined)
    if not m_frr:
        m_frr = re.search(r"(?:flow rate ratio|volume ratio|aqueous to organic)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*:\s*1", combined)
    if m_frr:
        val = float(m_frr.group(1))
        if 1.0 <= val <= 10.0:
            frr_aq_to_org = val

    # 4. Administration route from bioactivity_profile / synthesis_info
    if any(k in combined for k in ["subcutaneous", "s.c.", "sc injection", "subcutaneously"]):
        route = "Subcutaneous"
    elif any(k in combined for k in ["intramuscular", "i.m.", "im injection", "intramuscularly"]):
        route = "Intramuscular"
    elif any(k in combined for k in ["intradermal", "i.d.", "id injection", "intradermally"]):
        route = "Intradermal"
    elif any(k in combined for k in ["intravenous", "i.v.", "tail vein", "intravenously", "systemic"]):
        route = "Intravenous"
    elif any(k in combined for k in ["intranasal", "nebuliz", "inhalation", "intratracheal", "pulmonary"]):
        route = "Inhaled / Intranasal"
    elif any(k in combined for k in ["hela", "hek293", "dc2.4", "raw264", "in vitro", "cell line", "huh7", "a549", "jurkat", "bmdc"]):
        route = "In Vitro"
    else:
        route = "Other / Unspecified"

    return {
        "is_microfluidic": is_microfluidic,
        "mixing_method_label": mixing_label,
        "np_ratio_obs": np_ratio,
        "frr_aq_to_org_obs": frr_aq_to_org,
        "route": route,
    }


def compute_smiles_descriptors(smiles_cache: Dict[str, Dict[str, float]], smiles: Any, prefix: str) -> Dict[str, float]:
    """Compute exact RDKit descriptors from a SMILES string in the CSV. Returns np.nan if SMILES is missing/invalid."""
    keys = ["mw", "logp", "tpsa", "rot_bonds", "fsp3", "hba", "hbd", "heavy_atoms"]
    if pd.isna(smiles) or not str(smiles).strip() or str(smiles).strip().lower() == "nan":
        return {f"{prefix}_{k}": np.nan for k in keys}
    s = str(smiles).strip()
    if s not in smiles_cache:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            smiles_cache[s] = {k: np.nan for k in keys}
        else:
            smiles_cache[s] = {
                "mw": float(Descriptors.MolWt(mol)),
                "logp": float(Descriptors.MolLogP(mol)),
                "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
                "rot_bonds": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
                "fsp3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
                "hba": float(rdMolDescriptors.CalcNumHBA(mol)),
                "hbd": float(rdMolDescriptors.CalcNumHBD(mol)),
                "heavy_atoms": float(mol.GetNumHeavyAtoms()),
            }
    return {f"{prefix}_{k}": smiles_cache[s][k] for k in keys}


ATLAS_FEATURE_COLS = [
    "il_mol_pct",
    "hl_mol_pct",
    "chol_mol_pct",
    "peg_mol_pct",
    "il_to_peg_ratio",
    "chol_to_hl_ratio",
    "is_microfluidic",
    "np_ratio_obs",
    "il_mw",
    "il_logp",
    "il_tpsa",
    "il_rot_bonds",
    "il_fsp3",
    "il_hba",
    "peg_mw",
    "peg_logp",
    "peg_tpsa",
    "hl_mw",
    "hl_logp",
]

FEATURE_NAME_ZH_MAP = {
    "il_mol_pct": "可电离脂质摩尔比 IL (mol%)",
    "hl_mol_pct": "辅助磷脂摩尔比 HL (mol%)",
    "chol_mol_pct": "胆固醇摩尔比 Chol (mol%)",
    "peg_mol_pct": "PEG脂质摩尔比 PEG (mol%)",
    "il_to_peg_ratio": "可电离脂质/PEG摩尔比 (IL/PEG)",
    "chol_to_hl_ratio": "胆固醇/辅助磷脂摩尔比 (Chol/HL)",
    "is_microfluidic": "微流控混匀工艺 (Microfluidic=1, 手工=0)",
    "np_ratio_obs": "文献实测标注氮磷比 (N/P Ratio)",
    "il_mw": "可电离脂质分子量 (IL MW, RDKit)",
    "il_logp": "可电离脂质脂水分配系数 (IL cLogP, RDKit)",
    "il_tpsa": "可电离脂质极性表面积 (IL TPSA, RDKit)",
    "il_rot_bonds": "可电离脂质可旋转键数 (IL Rotatable Bonds)",
    "il_fsp3": "可电离脂质 sp³ 碳饱和度 (IL Fraction Csp³)",
    "il_hba": "可电离脂质氢键受体数 (IL HBA)",
    "peg_mw": "PEG脂质分子量 (PEG MW, RDKit)",
    "peg_logp": "PEG脂质疏水度 (PEG cLogP, RDKit)",
    "peg_tpsa": "PEG脂质极性表面积 (PEG TPSA, RDKit)",
    "hl_mw": "辅助磷脂分子量 (HL MW, RDKit)",
    "hl_logp": "辅助磷脂疏水度 (HL cLogP, RDKit)",
    "IL_to_nucleicacid_massratio": "可电离脂质/核酸质量比 (IL:NA Mass Ratio)",
    "Dose_ug_nucleicacid": "动物给药核酸剂量 (Dose μg)",
    "Heavy.Atoms": "可电离脂质重原子数 (Heavy Atoms)",
    "Rings": "可电离脂质环结构数 (Rings)",
    "Rotatable.Bonds": "可电离脂质可旋转键数 (Rotatable Bonds)",
    "van.der.Waals.Molecular.Volume": "可电离脂质范德华分子体积 (vdW Volume)",
    "Topological.Polar.Surface.Area": "可电离脂质极性表面积 (TPSA)",
    "Hydrogen.Bond.Donors": "可电离脂质氢键供体数 (HBD)",
    "Hydrogen.Bond.Acceptors": "可电离脂质氢键受体数 (HBA)",
    "LogP": "可电离脂质疏水常数 (cLogP)",
    "Molar.Refractivity": "可电离脂质摩尔折射率 (Molar Refractivity)",
    "Fraction.sp3.Carbons": "可电离脂质 sp³ 碳比例 (Fraction Csp³)",
    "Nitrogen.Count": "可电离脂质氮原子数 (Nitrogen Count)",
    "Molecular.Weight": "可电离脂质分子量 (Molecular Weight)",
    "has_ester": "含可降解酯键 (Has Ester Bond)",
    "has_carbonate": "含碳酸酯键 (Has Carbonate Bond)",
    "has_disulfide": "含二硫键 (Has Disulfide Bond)",
}


def build_pure_empirical_bundle(raw_dir: str = "data/raw") -> Dict[str, Any]:
    """Load, parse, and analyze 100% real empirical data from LNP_ATLAS.csv and LNPDB.csv."""
    if not os.path.exists(raw_dir) and os.path.exists("lnp_gmn3pro/data/raw"):
        raw_dir = "lnp_gmn3pro/data/raw"

    atlas_path = os.path.join(raw_dir, "LNP_ATLAS.csv")
    lnpdb_path = os.path.join(raw_dir, "LNPDB.csv")

    df_atlas_raw = pd.read_csv(atlas_path, encoding="ISO-8859-1", low_memory=False)
    df_lnpdb_raw = pd.read_csv(lnpdb_path, encoding="ISO-8859-1", low_memory=False)

    smiles_cache: Dict[str, Dict[str, float]] = {}

    # ==========================================================================
    # 1. CLEAN LNP_ATLAS (Preserving ONLY real observed measurements; NaNs stay NaN)
    # ==========================================================================
    atlas_rows = []
    for idx, row in df_atlas_raw.iterrows():
        doi_str = str(row.get("paper_doi", ""))
        ratios = disambiguate_atlas_molar_ratios(row.get("lipid_molar_ratio"), doi_str)
        if ratios is None:
            continue
        il_pct, hl_pct, chol_pct, peg_pct = ratios
        max_peg_allowed = 35.0 if "10.1016/j.ijpharm.2023.123050" in doi_str else 15.0
        if peg_pct <= 0.05 or peg_pct > max_peg_allowed or il_pct < 10.0:
            continue

        obs_size = parse_numeric_value(row.get("particle_size_nm_std"))
        if pd.notnull(obs_size) and not (20.0 <= obs_size <= 350.0):
            obs_size = np.nan
        obs_pdi = parse_numeric_value(row.get("pdi_std"))
        if pd.notnull(obs_pdi) and not (0.001 <= obs_pdi <= 0.60):
            obs_pdi = np.nan
        obs_ee = parse_numeric_value(row.get("encapsulation_efficiency_percent_std"))
        if pd.notnull(obs_ee) and not (10.0 <= obs_ee <= 100.0):
            obs_ee = np.nan
        obs_zeta = parse_numeric_value(row.get("zeta_potential_mv_std"))
        if pd.notnull(obs_zeta) and not (-60.0 <= obs_zeta <= 60.0):
            obs_zeta = np.nan

        syn_meta = parse_atlas_synthesis_and_route(
            row.get("synthesis_info"),
            row.get("bioactivity_profile"),
        )

        il_desc = compute_smiles_descriptors(smiles_cache, row.get("ionizable_lipid_smiles"), "il")
        peg_desc = compute_smiles_descriptors(smiles_cache, row.get("peg_lipid_smiles"), "peg")
        hl_desc = compute_smiles_descriptors(smiles_cache, row.get("helper_lipid_smiles"), "hl")

        rec = {
            "record_id": f"ATLAS_{row.get('lnp_id', idx)}",
            "lnp_id_num": int(row.get("lnp_id", idx)),
            "dataset_source": "LNP_ATLAS (Literature)",
            "publication_id": str(row.get("paper_doi", "N/A")).strip(),
            "paper_title": str(row.get("paper_title", "")).strip(),
            "paper_year": row.get("paper_year", np.nan),
            "ionizable_lipid": str(row.get("ionizable_lipid", "Custom lipid")).strip(),
            "ionizable_lipid_smiles": str(row.get("ionizable_lipid_smiles", "")).strip(),
            "helper_lipid": str(row.get("helper_lipid", "DSPC")).strip(),
            "peg_lipid": str(row.get("peg_lipid", "DMG-PEG2000")).strip(),
            "sterol_lipid": str(row.get("sterol_lipid", "Cholesterol")).strip(),
            "raw_ratio_str": str(row.get("lipid_molar_ratio", "")).strip(),
            "molar_ratio_str": f"{il_pct:.1f} : {hl_pct:.1f} : {chol_pct:.1f} : {peg_pct:.2f}",
            "il_mol_pct": round(il_pct, 2),
            "hl_mol_pct": round(hl_pct, 2),
            "chol_mol_pct": round(chol_pct, 2),
            "peg_mol_pct": round(peg_pct, 2),
            "il_to_peg_ratio": round(il_pct / max(peg_pct, 0.05), 2),
            "chol_to_hl_ratio": round(chol_pct / max(hl_pct, 0.5), 2),
            "np_ratio_obs": syn_meta["np_ratio_obs"],
            "frr_aq_to_org_obs": syn_meta["frr_aq_to_org_obs"],
            "is_microfluidic": syn_meta["is_microfluidic"],
            "mixing_method_label": syn_meta["mixing_method_label"],
            "route": syn_meta["route"],
            "target_type": str(row.get("target_type", "mRNA")).strip(),
            "size_nm_obs": obs_size,
            "pdi_obs": obs_pdi,
            "ee_pct_obs": obs_ee,
            "zeta_mv_obs": obs_zeta,
            "size_raw_str": str(row.get("particle_size_nm_std", "")),
            "pdi_raw_str": str(row.get("pdi_std", "")),
            "ee_raw_str": str(row.get("encapsulation_efficiency_percent_std", "")),
            "synthesis_info": str(row.get("synthesis_info", "")),
            "bioactivity_profile": str(row.get("bioactivity_profile", "")),
            **il_desc,
            **peg_desc,
            **hl_desc,
        }
        atlas_rows.append(rec)

    df_atlas = pd.DataFrame(atlas_rows)

    # ==========================================================================
    # 2. CLEAN LNPDB (Preserving real Experiment_method & Experiment_value)
    # ==========================================================================
    valid_lnpdb = df_lnpdb_raw.dropna(
        subset=["IL_molratio", "HL_molratio", "CHL_molratio", "PEG_molratio", "Experiment_value"]
    ).copy()
    tot_ratio = (
        valid_lnpdb["IL_molratio"]
        + valid_lnpdb["HL_molratio"]
        + valid_lnpdb["CHL_molratio"]
        + valid_lnpdb["PEG_molratio"]
    )
    valid_lnpdb = valid_lnpdb[
        (tot_ratio > 0)
        & (valid_lnpdb["PEG_molratio"] > 0.05)
        & (valid_lnpdb["PEG_molratio"] <= 15.0)
        & (valid_lnpdb["IL_molratio"] >= 10.0)
    ].copy()
    tot_ratio = (
        valid_lnpdb["IL_molratio"]
        + valid_lnpdb["HL_molratio"]
        + valid_lnpdb["CHL_molratio"]
        + valid_lnpdb["PEG_molratio"]
    )
    valid_lnpdb["il_mol_pct"] = (valid_lnpdb["IL_molratio"] / tot_ratio * 100.0).round(2)
    valid_lnpdb["hl_mol_pct"] = (valid_lnpdb["HL_molratio"] / tot_ratio * 100.0).round(2)
    valid_lnpdb["chol_mol_pct"] = (valid_lnpdb["CHL_molratio"] / tot_ratio * 100.0).round(2)
    valid_lnpdb["peg_mol_pct"] = (valid_lnpdb["PEG_molratio"] / tot_ratio * 100.0).round(2)
    valid_lnpdb["molar_ratio_str"] = (
        valid_lnpdb["il_mol_pct"].round(1).astype(str)
        + " : "
        + valid_lnpdb["hl_mol_pct"].round(1).astype(str)
        + " : "
        + valid_lnpdb["chol_mol_pct"].round(1).astype(str)
        + " : "
        + valid_lnpdb["peg_mol_pct"].round(2).astype(str)
    )
    valid_lnpdb["publication_id"] = valid_lnpdb["Publication_PMID"].apply(
        lambda x: f"PMID:{int(float(x))}" if pd.notnull(x) else "PMID:N/A"
    )

    invivo_mask = valid_lnpdb["Route_of_administration"].isin(
        ["intramuscular", "intradermal", "intravenous", "intratracheal"]
    )
    special_invitro_mask = valid_lnpdb["Experiment_method"].isin(["hemolysis_percent"]) | valid_lnpdb["Publication_PMID"].isin([37985700.0, 39875076.0])
    df_lnpdb_focus = valid_lnpdb[invivo_mask | special_invitro_mask].copy()

    df_lnpdb_dedup = (
        valid_lnpdb.drop_duplicates(
            subset=["IL_SMILES", "il_mol_pct", "hl_mol_pct", "chol_mol_pct", "peg_mol_pct", "Route_of_administration", "Experiment_method"]
        )
        .copy()
        .reset_index(drop=True)
    )

    # ==========================================================================
    # 3. EMPIRICAL QUANTILE DISTRIBUTION OF MOLAR RATIOS (LNP_ATLAS + LNPDB)
    # ==========================================================================
    chem_space_atlas = df_atlas[
        ["record_id", "dataset_source", "publication_id", "ionizable_lipid", "helper_lipid", "peg_lipid", "il_mol_pct", "hl_mol_pct", "chol_mol_pct", "peg_mol_pct", "route", "size_nm_obs", "pdi_obs", "ee_pct_obs"]
    ].copy()
    chem_space_atlas["raw_experiment_method"] = "DLS_Size_nm / RiboGreen_EE"
    chem_space_atlas["raw_experiment_value"] = chem_space_atlas["size_nm_obs"]

    chem_space_lnpdb = pd.DataFrame({
        "record_id": df_lnpdb_dedup["LNP_ID"],
        "dataset_source": "LNPDB (Public High-Throughput)",
        "publication_id": df_lnpdb_dedup["publication_id"],
        "ionizable_lipid": df_lnpdb_dedup["IL_name"],
        "helper_lipid": df_lnpdb_dedup["HL_name"],
        "peg_lipid": df_lnpdb_dedup["PEG_name"],
        "il_mol_pct": df_lnpdb_dedup["il_mol_pct"],
        "hl_mol_pct": df_lnpdb_dedup["hl_mol_pct"],
        "chol_mol_pct": df_lnpdb_dedup["chol_mol_pct"],
        "peg_mol_pct": df_lnpdb_dedup["peg_mol_pct"],
        "route": df_lnpdb_dedup["Route_of_administration"],
        "size_nm_obs": np.where(df_lnpdb_dedup["Experiment_method"] == "diameter", df_lnpdb_dedup["Experiment_value"], np.nan),
        "pdi_obs": np.nan,
        "ee_pct_obs": np.nan,
        "raw_experiment_method": df_lnpdb_dedup["Experiment_method"],
        "raw_experiment_value": df_lnpdb_dedup["Experiment_value"],
    })
    df_empirical_space = pd.concat([chem_space_atlas, chem_space_lnpdb], ignore_index=True)

    quantile_rows = []
    for col_code, col_name_zh in [
        ("il_mol_pct", "可电离脂质摩尔比 IL (mol%)"),
        ("hl_mol_pct", "辅助脂质摩尔比 HL (mol%)"),
        ("chol_mol_pct", "胆固醇摩尔比 Chol (mol%)"),
        ("peg_mol_pct", "PEG-脂质摩尔比 PEG (mol%)"),
        ("size_nm_obs", "实测流体力学粒径 Size (nm) [LNP_ATLAS + LNPDB]"),
        ("pdi_obs", "实测多分散指数 PDI [LNP_ATLAS]"),
        ("ee_pct_obs", "实测包封率 EE (%) [LNP_ATLAS]"),
    ]:
        s = df_empirical_space[col_code].dropna()
        quantile_rows.append({
            "变量名称": col_name_zh,
            "真实非空样本数 (n)": int(len(s)),
            "最小值 (Min)": round(float(s.min()), 2),
            "P5 (5%分位)": round(float(s.quantile(0.05)), 2),
            "P25 (下四分位)": round(float(s.quantile(0.25)), 2),
            "中位数 (Median)": round(float(s.quantile(0.50)), 2),
            "均值 (Mean)": round(float(s.mean()), 2),
            "P75 (上四分位)": round(float(s.quantile(0.75)), 2),
            "P95 (95%分位)": round(float(s.quantile(0.95)), 2),
            "最大值 (Max)": round(float(s.max()), 2),
        })
    df_quantiles = pd.DataFrame(quantile_rows)

    ratio_series = (
        df_empirical_space["il_mol_pct"].round(1).astype(str)
        + " : "
        + df_empirical_space["hl_mol_pct"].round(1).astype(str)
        + " : "
        + df_empirical_space["chol_mol_pct"].round(1).astype(str)
        + " : "
        + df_empirical_space["peg_mol_pct"].round(1).astype(str)
    )
    top_ratios_vc = ratio_series.value_counts().head(10).reset_index()
    top_ratios_vc.columns = ["四组分摩尔比 (IL : HL : Chol : PEG)", "公开库真实记录数 (n)"]
    top_ratios_vc["占公开库比例 (%)"] = (top_ratios_vc["公开库真实记录数 (n)"] / len(df_empirical_space) * 100.0).round(2)

    # ==========================================================================
    # 4. GROUPED DESCRIPTIVE STATISTICS (Route, Mixing Method, Helper/PEG Lipid)
    # ==========================================================================
    route_stats_rows = []
    for rt, grp in df_atlas.groupby("route"):
        sz = grp["size_nm_obs"].dropna()
        pd_s = grp["pdi_obs"].dropna()
        ee_s = grp["ee_pct_obs"].dropna()
        if len(sz) >= 5:
            route_stats_rows.append({
                "给药途径 (Route)": rt,
                "总记录数 (n)": int(len(grp)),
                "实测粒径样本数 (n_size)": int(len(sz)),
                "粒径中位数 (nm)": round(float(sz.median()), 1),
                "粒径四分位距 P25–P75 (nm)": f"{sz.quantile(0.25):.1f} – {sz.quantile(0.75):.1f}",
                "粒径 <100 nm 达标率 (%)": round(float((sz < 100.0).mean() * 100.0), 1),
                "PDI 中位数": round(float(pd_s.median()), 3) if len(pd_s) > 0 else np.nan,
                "包封率 EE 中位数 (%)": round(float(ee_s.median()), 1) if len(ee_s) > 0 else np.nan,
            })
    df_route_stats = pd.DataFrame(route_stats_rows).sort_values("总记录数 (n)", ascending=False).reset_index(drop=True)

    mixing_stats_rows = []
    for mx, grp in df_atlas.groupby("mixing_method_label"):
        sz = grp["size_nm_obs"].dropna()
        pd_s = grp["pdi_obs"].dropna()
        ee_s = grp["ee_pct_obs"].dropna()
        if len(sz) >= 5:
            mixing_stats_rows.append({
                "混匀工艺类别": mx,
                "总记录数 (n)": int(len(grp)),
                "粒径中位数 (nm)": round(float(sz.median()), 1),
                "粒径 P25–P75 (nm)": f"{sz.quantile(0.25):.1f} – {sz.quantile(0.75):.1f}",
                "粒径 <100 nm 占比 (%)": round(float((sz < 100.0).mean() * 100.0), 1),
                "PDI 中位数": round(float(pd_s.median()), 3) if len(pd_s) > 0 else np.nan,
                "包封率 EE 中位数 (%)": round(float(ee_s.median()), 1) if len(ee_s) > 0 else np.nan,
            })
    df_mixing_stats = pd.DataFrame(mixing_stats_rows).sort_values("粒径中位数 (nm)").reset_index(drop=True)

    # ==========================================================================
    # 5. CURATED REAL EXPERIMENTAL EVIDENCE TABLES FROM LNP_ATLAS & LNPDB
    # ==========================================================================
    df_sc_jconrel = df_atlas[
        df_atlas["publication_id"].str.contains("10.1016/j.jconrel.2025.01.071", na=False)
    ].copy().sort_values("lnp_id_num")

    df_repeat_bmr = df_atlas[
        df_atlas["publication_id"].str.contains("10.34133/bmr.0017", na=False)
    ].copy().sort_values("lnp_id_num")
    maintained_pct, antipeg_igm, comp_c5a = [], [], []
    for _, r in df_repeat_bmr.iterrows():
        bio = str(r["bioactivity_profile"])
        m_exp = re.search(r"(\d+(?:\.\d+)?)%\s*protein expression maintained", bio)
        maintained_pct.append(float(m_exp.group(1)) if m_exp else np.nan)
        m_igm = re.search(r"Anti-PEG IgM:\s*(\d+(?:\.\d+)?)", bio)
        antipeg_igm.append(float(m_igm.group(1)) if m_igm else np.nan)
        m_c5a = re.search(r"Complement C5a:\s*(\d+(?:\.\d+)?)", bio)
        comp_c5a.append(float(m_c5a.group(1)) if m_c5a else np.nan)
    df_repeat_bmr["second_dose_maintained_expression_pct"] = maintained_pct
    df_repeat_bmr["measured_anti_peg_igm_u_ml"] = antipeg_igm
    df_repeat_bmr["measured_complement_c5a_pg_ml"] = comp_c5a

    df_mc3_mtna = df_atlas[
        df_atlas["publication_id"].str.contains("10.1038/mtna.2014.61", na=False)
        & df_atlas["size_nm_obs"].notna()
    ].copy().sort_values("peg_mol_pct")

    df_sc_miao = df_atlas[
        df_atlas["publication_id"].str.contains("10.1038/s41587-019-0247-3", na=False)
    ].copy().sort_values("lnp_id_num")
    ctl_lysis, elispot_vals = [], []
    for _, r in df_sc_miao.iterrows():
        bio = str(r["bioactivity_profile"])
        m_ctl = re.search(r"CTL lysis:\s*(\d+(?:\.\d+)?)", bio)
        ctl_lysis.append(float(m_ctl.group(1)) if m_ctl else np.nan)
        m_eli = re.search(r"ELISpot:\s*(\d+(?:\.\d+)?)", bio)
        elispot_vals.append(float(m_eli.group(1)) if m_eli else np.nan)
    df_sc_miao["measured_ctl_lysis_pct"] = ctl_lysis
    df_sc_miao["measured_elispot_spots"] = elispot_vals

    df_lnpdb_peg8 = valid_lnpdb[valid_lnpdb["Publication_PMID"] == 40131321.0][
        ["LNP_ID", "IL_name", "HL_name", "PEG_name", "il_mol_pct", "hl_mol_pct", "chol_mol_pct", "peg_mol_pct", "Route_of_administration", "Model_type", "Experiment_method", "Experiment_value"]
    ].copy().sort_values("Experiment_value", ascending=False)

    df_lnpdb_spikevax = valid_lnpdb[valid_lnpdb["Publication_PMID"].isin([39502027.0, 29786478.0])][
        ["LNP_ID", "publication_id", "IL_name", "HL_name", "PEG_name", "il_mol_pct", "hl_mol_pct", "chol_mol_pct", "peg_mol_pct", "Route_of_administration", "Model_type", "Experiment_method", "Experiment_value"]
    ].copy().sort_values("Experiment_value", ascending=False)

    df_lnpdb_peg_sweeps = valid_lnpdb[valid_lnpdb["Publication_PMID"].isin([37127709.0, 39875076.0, 37985076.0, 37985700.0])].copy()
    df_lnpdb_peg_sweeps["peg_bin"] = df_lnpdb_peg_sweeps["peg_mol_pct"].round(1)

    # ==========================================================================
    # 6. EMPIRICAL PATTERN MINING: UNIVARIATE SPEARMAN & TREE-SHAP ATTRIBUTION
    # ==========================================================================
    cat_atlas = pd.get_dummies(df_atlas[["target_type", "route", "helper_lipid", "peg_lipid"]], drop_first=False)
    X_atlas_df = pd.concat([df_atlas[ATLAS_FEATURE_COLS], cat_atlas], axis=1)
    X_atlas_df = X_atlas_df.loc[:, ~X_atlas_df.columns.duplicated()].astype(float)

    empirical_metrics_list = []
    test_scatter_dict = {}
    shap_dict = {}
    univariate_dict = {}

    for endpoint_col, label_zh, unit_str in [
        ("size_nm_obs", "实测粒径 Size (nm) [LNP_ATLAS]", "nm"),
        ("pdi_obs", "实测多分散指数 PDI [LNP_ATLAS]", "PDI"),
        ("ee_pct_obs", "实测包封率 EE (%) [LNP_ATLAS]", "%"),
    ]:
        mask = df_atlas[endpoint_col].notna()
        X_sub = X_atlas_df.loc[mask]
        y_sub = df_atlas.loc[mask, endpoint_col].astype(float).values
        meta_sub = df_atlas.loc[mask, ["record_id", "ionizable_lipid", "helper_lipid", "peg_lipid", "molar_ratio_str", "publication_id"]].reset_index(drop=True)

        # Compute direct univariate Spearman correlation for each numerical feature
        uni_rows = []
        for col in ATLAS_FEATURE_COLS:
            valid_pair = df_atlas.loc[mask, [col, endpoint_col]].dropna()
            if len(valid_pair) >= 15 and valid_pair[col].nunique() > 1:
                res = spearmanr(valid_pair[col], valid_pair[endpoint_col])
                uni_rows.append({
                    "特征英文名": col,
                    "特征名称": FEATURE_NAME_ZH_MAP.get(col, col),
                    "非空配对样本数 (n)": int(len(valid_pair)),
                    "Spearman 秩相关系数 (ρ)": round(float(res.statistic), 3),
                    "p-value": float(res.pvalue),
                    "相关性方向": "正相关 (↑随特征增大而升高)" if res.statistic > 0 else "负相关 (↓随特征增大而降低)",
                })
        univariate_dict[endpoint_col] = pd.DataFrame(uni_rows).sort_values(
            "Spearman 秩相关系数 (ρ)", key=lambda s: s.abs(), ascending=False
        ).reset_index(drop=True)

        idx_arr = np.arange(len(y_sub))
        tr_idx, te_idx = train_test_split(idx_arr, test_size=0.20, random_state=42)

        model = XGBRegressor(
            n_estimators=220,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=2,
        )
        model.fit(X_sub.iloc[tr_idx], y_sub[tr_idx])
        y_pred = model.predict(X_sub.iloc[te_idx])
        y_true = y_sub[te_idx]

        r2_val = float(r2_score(y_true, y_pred))
        rho_val = float(spearmanr(y_true, y_pred).statistic)
        mae_val = float(mean_absolute_error(y_true, y_pred))
        rmse_val = float(np.sqrt(mean_squared_error(y_true, y_pred)))

        empirical_metrics_list.append({
            "实测终点名称": label_zh,
            "数据来源": "LNP_ATLAS.csv (真实文献湿实验)",
            "真实非空总样本数 (n)": int(len(y_sub)),
            "独立测试集样本数 (n_test)": int(len(te_idx)),
            "测试集 Spearman 秩相关 (ρ)": round(rho_val, 3),
            "测试集决定系数 (R²)": round(r2_val, 3),
            "测试集平均绝对误差 (MAE)": f"{mae_val:.2f} {unit_str}",
            "测试集均方根误差 (RMSE)": f"{rmse_val:.2f} {unit_str}",
        })

        scatter_df = meta_sub.iloc[te_idx].copy()
        scatter_df["measured_value"] = y_true
        scatter_df["predicted_value"] = y_pred
        test_scatter_dict[endpoint_col] = scatter_df

        explainer = shap.TreeExplainer(model)
        X_te_df = X_sub.iloc[te_idx]
        shap_vals = explainer.shap_values(X_te_df)
        core_feat_indices = [i for i, col in enumerate(X_sub.columns) if col in ATLAS_FEATURE_COLS]
        shap_rows = []
        for i in core_feat_indices:
            col_name = X_sub.columns[i]
            x_col = X_te_df.iloc[:, i].values
            sv_col = shap_vals[:, i]
            valid_m = ~np.isnan(x_col) & ~np.isnan(sv_col)
            if np.sum(valid_m) >= 5 and len(np.unique(x_col[valid_m])) > 1 and len(np.unique(sv_col[valid_m])) > 1:
                dir_corr = float(spearmanr(x_col[valid_m], sv_col[valid_m]).statistic)
            else:
                dir_corr = float(np.mean(sv_col))
            shap_rows.append({
                "feature": col_name,
                "feature_zh": FEATURE_NAME_ZH_MAP.get(col_name, col_name),
                "mean_abs_shap": float(np.mean(np.abs(sv_col))),
                "mean_signed_shap": dir_corr,
            })
        shap_dict[endpoint_col] = pd.DataFrame(shap_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    # Also compute SHAP & univariate correlations on LNPDB Real In Vivo Expression (IM + ID + IV + IT)
    invivo_df = valid_lnpdb[
        valid_lnpdb["Route_of_administration"].isin(["intramuscular", "intradermal", "intravenous", "intratracheal"])
        & valid_lnpdb["Experiment_method"].isin(["luminescence_normalized", "protein_adundance_normalized", "luminescence_relative_to_Spikevax"])
    ].copy().reset_index(drop=True)

    lnpdb_num_cols = [
        "il_mol_pct",
        "hl_mol_pct",
        "chol_mol_pct",
        "peg_mol_pct",
        "IL_to_nucleicacid_massratio",
        "Dose_ug_nucleicacid",
        "Heavy.Atoms",
        "Rings",
        "Rotatable.Bonds",
        "van.der.Waals.Molecular.Volume",
        "Topological.Polar.Surface.Area",
        "Hydrogen.Bond.Donors",
        "Hydrogen.Bond.Acceptors",
        "LogP",
        "Molar.Refractivity",
        "Fraction.sp3.Carbons",
        "Nitrogen.Count",
        "Molecular.Weight",
        "has_ester",
        "has_carbonate",
        "has_disulfide",
    ]
    uni_iv_rows = []
    for col in lnpdb_num_cols:
        valid_pair = invivo_df[[col, "Experiment_value"]].dropna()
        if len(valid_pair) >= 15 and valid_pair[col].nunique() > 1:
            res = spearmanr(valid_pair[col], valid_pair["Experiment_value"])
            uni_iv_rows.append({
                "特征英文名": col,
                "特征名称": FEATURE_NAME_ZH_MAP.get(col, col),
                "非空配对样本数 (n)": int(len(valid_pair)),
                "Spearman 秩相关系数 (ρ)": round(float(res.statistic), 3),
                "p-value": float(res.pvalue),
                "相关性方向": "正相关 (↑随特征增大而升高)" if res.statistic > 0 else "负相关 (↓随特征增大而降低)",
            })
    univariate_dict["lnpdb_invivo_exp"] = pd.DataFrame(uni_iv_rows).sort_values(
        "Spearman 秩相关系数 (ρ)", key=lambda s: s.abs(), ascending=False
    ).reset_index(drop=True)

    lnpdb_cat = pd.get_dummies(
        invivo_df[["Route_of_administration", "Model_type", "Experiment_method", "HL_name", "PEG_name", "Mixing_method"]],
        drop_first=False,
    )
    X_lnpdb = pd.concat([invivo_df[lnpdb_num_cols], lnpdb_cat], axis=1).astype(float)
    y_lnpdb = invivo_df["Experiment_value"].astype(float).values

    tr_iv, te_iv = train_test_split(np.arange(len(y_lnpdb)), test_size=0.20, random_state=42)
    m_lnpdb = XGBRegressor(
        n_estimators=220,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=2,
    )
    m_lnpdb.fit(X_lnpdb.iloc[tr_iv], y_lnpdb[tr_iv])
    pred_iv = m_lnpdb.predict(X_lnpdb.iloc[te_iv])
    true_iv = y_lnpdb[te_iv]

    empirical_metrics_list.append({
        "实测终点名称": "实测体内表达量 Experiment_value [LNPDB IM/ID/IV]",
        "数据来源": "LNPDB.csv (真实动物体内实验)",
        "真实非空总样本数 (n)": int(len(y_lnpdb)),
        "独立测试集样本数 (n_test)": int(len(te_iv)),
        "测试集 Spearman 秩相关 (ρ)": round(float(spearmanr(true_iv, pred_iv).statistic), 3),
        "测试集决定系数 (R²)": round(float(r2_score(true_iv, pred_iv)), 3),
        "测试集平均绝对误差 (MAE)": f"{mean_absolute_error(true_iv, pred_iv):.3f}",
        "测试集均方根误差 (RMSE)": f"{np.sqrt(mean_squared_error(true_iv, pred_iv)):.3f}",
    })

    scatter_iv = invivo_df.iloc[te_iv][["LNP_ID", "IL_name", "HL_name", "PEG_name", "molar_ratio_str", "Route_of_administration", "publication_id"]].copy()
    scatter_iv.rename(columns={"LNP_ID": "record_id", "IL_name": "ionizable_lipid", "HL_name": "helper_lipid", "PEG_name": "peg_lipid"}, inplace=True)
    scatter_iv["measured_value"] = true_iv
    scatter_iv["predicted_value"] = pred_iv
    test_scatter_dict["lnpdb_invivo_exp"] = scatter_iv

    explainer_iv = shap.TreeExplainer(m_lnpdb)
    X_iv_te = X_lnpdb.iloc[te_iv]
    shap_vals_iv = explainer_iv.shap_values(X_iv_te)
    shap_rows_iv = []
    for i, col_name in enumerate(lnpdb_num_cols):
        x_col = X_iv_te.iloc[:, i].values
        sv_col = shap_vals_iv[:, i]
        valid_m = ~np.isnan(x_col) & ~np.isnan(sv_col)
        if np.sum(valid_m) >= 5 and len(np.unique(x_col[valid_m])) > 1 and len(np.unique(sv_col[valid_m])) > 1:
            dir_corr = float(spearmanr(x_col[valid_m], sv_col[valid_m]).statistic)
        else:
            dir_corr = float(np.mean(sv_col))
        shap_rows_iv.append({
            "feature": col_name,
            "feature_zh": FEATURE_NAME_ZH_MAP.get(col_name, col_name),
            "mean_abs_shap": float(np.mean(np.abs(sv_col))),
            "mean_signed_shap": dir_corr,
        })
    shap_dict["lnpdb_invivo_exp"] = pd.DataFrame(shap_rows_iv).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    # ==========================================================================
    # 7. EMPIRICAL SCREENING OF FORMULATIONS POTENTIALLY SUITED FOR SC INJECTION
    # ==========================================================================
    # Screen real interstitial records (Subcutaneous, Intradermal, Intramuscular) in LNP_ATLAS
    # meeting lymphatic drainage size (<100 nm) and colloidal quality (PDI <= 0.20, EE >= 80% when measured)
    sc_screen_mask = (
        df_atlas["route"].isin(["Subcutaneous", "Intradermal", "Intramuscular"])
        & (df_atlas["size_nm_obs"] <= 100.0)
        & (df_atlas["pdi_obs"].isna() | (df_atlas["pdi_obs"] <= 0.20))
        & (df_atlas["ee_pct_obs"].isna() | (df_atlas["ee_pct_obs"] >= 80.0))
    )
    df_sc_candidates_atlas = df_atlas[sc_screen_mask].copy()
    route_order = {"Subcutaneous": 0, "Intradermal": 1, "Intramuscular": 2}
    df_sc_candidates_atlas["route_rank"] = df_sc_candidates_atlas["route"].map(route_order).fillna(9)
    df_sc_candidates_atlas = df_sc_candidates_atlas.sort_values(
        ["route_rank", "size_nm_obs", "ee_pct_obs"], ascending=[True, True, False]
    ).reset_index(drop=True)

    return {
        "df_atlas": df_atlas,
        "df_lnpdb_focus": df_lnpdb_focus,
        "df_lnpdb_dedup": df_lnpdb_dedup,
        "df_empirical_space": df_empirical_space,
        "df_quantiles": df_quantiles,
        "top_ratios_vc": top_ratios_vc,
        "df_route_stats": df_route_stats,
        "df_mixing_stats": df_mixing_stats,
        "df_sc_jconrel": df_sc_jconrel,
        "df_repeat_bmr": df_repeat_bmr,
        "df_mc3_mtna": df_mc3_mtna,
        "df_sc_miao": df_sc_miao,
        "df_lnpdb_peg8": df_lnpdb_peg8,
        "df_lnpdb_spikevax": df_lnpdb_spikevax,
        "df_lnpdb_peg_sweeps": df_lnpdb_peg_sweeps,
        "empirical_metrics_df": pd.DataFrame(empirical_metrics_list),
        "test_scatter_dict": test_scatter_dict,
        "shap_dict": shap_dict,
        "univariate_dict": univariate_dict,
        "df_sc_candidates_atlas": df_sc_candidates_atlas,
    }


def save_empirical_bundle(output_path: str = "data/processed/empirical_bundle.pkl", raw_dir: str = "data/raw") -> Dict[str, Any]:
    """Build and persist the pure empirical data bundle."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    bundle = build_pure_empirical_bundle(raw_dir=raw_dir)
    joblib.dump(bundle, output_path)
    return bundle


if __name__ == "__main__":
    b = save_empirical_bundle()
    print(f"Saved empirical bundle: LNP_ATLAS={len(b['df_atlas'])}, LNPDB_dedup={len(b['df_lnpdb_dedup'])}, SC_candidates={len(b['df_sc_candidates_atlas'])}")
