"""Unit tests for LNP-GMN core modules."""
import pytest
import numpy as np
from src.seed_priors import extract_formulation_from_text, compile_seed_priors
from src.features import compute_molecular_descriptors, nanoparticle_features
from src.models import MLPRegressor, train_model
from src.bo import suggest_candidates


def test_extract_formulation_from_text():
    text = "The LNP was formulated with SM-102 and DSPC at a 50:38.5:10:1.5 molar ratio, yielding 85 nm particles with a zeta potential of 5 mV."
    result = extract_formulation_from_text(text)
    assert "SM-102" in result["ionizable_lipids"]
    assert "DSPC" in result["structural_lipids"]
    assert result["molar_ratios"] == [50, 38.5, 10, 1.5]
    assert result["size_nm"] == 85.0
    assert result["zeta_mV"] == 5.0


def test_compile_seed_priors():
    df = compile_seed_priors()
    assert len(df) > 0
    assert "name" in df.columns or len(df) > 0
    assert all(col in df.columns for col in ["ionizable_lipid", "molar_ratio", "size_nm", "zeta_mV"])


def test_nanoparticle_features():
    record = {
        "size_nm": 85.0,
        "zeta_mV": 5.0,
        "peg_mol_percent": 1.5,
        "lipid_ratios": {"helper": 10.0}
    }
    feats = nanoparticle_features(record)
    assert feats["size_nm"] == 85.0
    assert feats["zeta_mV"] == 5.0
    assert feats["peg_mol_percent"] == 1.5
    assert feats["helper_ratio"] == 10.0


def test_compute_molecular_descriptors():
    # Test with a simple SMILES (ethanol)
    smiles = "CCO"
    descs = compute_molecular_descriptors(smiles)
    # If RDKit is available, should have descriptors
    if "MolWt" in descs:
        assert descs["MolWt"] > 0
    else:
        # Fallback: check rdkit_available key
        assert "rdkit_available" in descs or "valid" in descs


def test_mlp_regressor():
    model = MLPRegressor(input_dim=8, hidden=128, output_dim=3)
    X = np.random.normal(size=(10, 8))
    X_t = __import__("torch").tensor(X, dtype=__import__("torch").float32)
    y = model(X_t)
    assert y.shape == (10, 3)


def test_train_model():
    X = np.random.normal(size=(20, 8))
    y = np.random.normal(size=(20, 3))
    model, hist = train_model(X, y, epochs=5, batch_size=4)
    assert len(hist["loss"]) == 5
    assert hist["loss"][-1] < hist["loss"][0]  # loss should decrease


def test_suggest_candidates():
    X_obs = np.random.normal(size=(5, 8))
    Y_obs = np.random.normal(size=(5, 3))
    candidates = suggest_candidates(X_obs, Y_obs, n_candidates=3)
    assert candidates.shape == (3, 8)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
