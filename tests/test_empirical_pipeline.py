"""Automated Unit Tests for the Pure Empirical LNP Data Analytics & SC Screening Pipeline."""
import os
import joblib
import numpy as np

from src.sc_tce_platform.empirical_analysis import (
    disambiguate_atlas_molar_ratios,
    parse_numeric_value,
    parse_atlas_synthesis_and_route,
    compute_smiles_descriptors,
)


def test_molar_ratio_disambiguation():
    # Format 1: [IL, PEG, Chol, HL] = 50:1.5:38.5:10 -> (50, 10, 38.5, 1.5)
    r1 = disambiguate_atlas_molar_ratios("50:1.5:38.5:10")
    assert np.allclose(r1, (50.0, 10.0, 38.5, 1.5), atol=0.1)

    # Format 2: [IL, HL, Chol, PEG] = 46.3:9.4:42.7:1.6 -> (46.3, 9.4, 42.7, 1.6)
    r2 = disambiguate_atlas_molar_ratios("46.3:9.4:42.7:1.6")
    assert np.allclose(r2, (46.3, 9.4, 42.7, 1.6), atol=0.1)

    # Format 3: [IL, Chol, HL, PEG] = 50:38.5:10:1.5 -> (50, 10, 38.5, 1.5)
    r3 = disambiguate_atlas_molar_ratios("50:38.5:10:1.5")
    assert np.allclose(r3, (50.0, 10.0, 38.5, 1.5), atol=0.1)


def test_no_guessed_defaults_in_synthesis_parser():
    # When synthesis_info does not state N/P or FRR, parser must return np.nan (never guessed defaults)
    meta = parse_atlas_synthesis_and_route("Prepared by microfluidic mixing", "Subcutaneous injection in mice")
    assert meta["is_microfluidic"] == 1.0
    assert meta["route"] == "Subcutaneous"
    assert np.isnan(meta["np_ratio_obs"])
    assert np.isnan(meta["frr_aq_to_org_obs"])


def test_rdkit_smiles_descriptors():
    cache = {}
    desc = compute_smiles_descriptors(cache, "CCCCCCCCCCCCCCCC(=O)OCC(COP(=O)(O)OCC[N+](C)(C)C)OC(=O)CCCCCCCCCCCCCCC", "hl")
    assert desc["hl_mw"] > 700.0
    assert not np.isnan(desc["hl_logp"])

    missing_desc = compute_smiles_descriptors(cache, np.nan, "il")
    assert np.isnan(missing_desc["il_mw"])


def test_empirical_bundle_integrity():
    assert os.path.exists("data/raw/LNP_ATLAS.csv")
    assert os.path.exists("data/raw/LNPDB.csv")
    assert os.path.exists("data/processed/empirical_bundle.pkl")

    bundle = joblib.load("data/processed/empirical_bundle.pkl")

    # 1. Strictly two real dataset sources, 15,513 records
    df_all = bundle["df_empirical_space"]
    assert set(df_all["dataset_source"].unique()) == {"LNP_ATLAS (Literature)", "LNPDB (Public High-Throughput)"}
    assert len(df_all) == 15513

    # 2. Exact empirical quantiles
    df_q = bundle["df_quantiles"]
    assert np.isclose(df_q.iloc[0]["P25 (下四分位)"], 35.0, atol=0.1)
    assert np.isclose(df_q.iloc[0]["P75 (上四分位)"], 50.0, atol=0.1)
    assert np.isclose(df_q.iloc[3]["P25 (下四分位)"], 1.5, atol=0.1)
    assert np.isclose(df_q.iloc[3]["P75 (上四分位)"], 2.5, atol=0.1)

    # 3. Controlled experimental cohorts & SHAP / univariate pattern mining tables
    assert len(bundle["df_sc_jconrel"]) == 13
    assert len(bundle["df_repeat_bmr"]) == 6
    assert len(bundle["df_lnpdb_peg8"]) == 8
    assert len(bundle["empirical_metrics_df"]) == 4
    assert len(bundle["univariate_dict"]) == 4
    assert len(bundle["shap_dict"]) == 4
    assert len(bundle["df_sc_candidates_atlas"]) >= 15
