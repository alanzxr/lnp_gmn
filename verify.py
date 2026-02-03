"""Comprehensive verification script for LNP-GMN platform."""
import sys
import numpy as np

def test_imports():
    """Verify all core imports work."""
    print("✓ Testing imports...")
    try:
        from src.data_loader import load_csv_dataset, ingest_paper_text, load_seed_priors
        from src.features import compute_molecular_descriptors, nanoparticle_features
        from src.models import MLPRegressor, train_model
        from src.bo import suggest_candidates
        from src.active_learning import active_loop, simulate_experiment
        from src.seed_priors import compile_seed_priors, extract_formulation_from_text
        print("  ✓ All imports successful")
        return True
    except Exception as e:
        print(f"  ✗ Import failed: {e}")
        return False


def test_seed_priors():
    """Verify seed priors work."""
    print("✓ Testing seed priors...")
    try:
        from src.seed_priors import compile_seed_priors, extract_formulation_from_text
        priors = compile_seed_priors()
        assert len(priors) >= 3, "Expected at least 3 priors"
        
        text = "SM-102 at 50:38.5:10:1.5 ratio, 85 nm, 5 mV"
        result = extract_formulation_from_text(text)
        assert "SM-102" in result["ionizable_lipids"]
        print(f"  ✓ Loaded {len(priors)} seed priors")
        return True
    except Exception as e:
        print(f"  ✗ Seed priors test failed: {e}")
        return False


def test_features():
    """Verify feature extraction."""
    print("✓ Testing feature extraction...")
    try:
        from src.features import nanoparticle_features, compute_molecular_descriptors
        
        record = {
            "size_nm": 85.0,
            "zeta_mV": 5.0,
            "peg_mol_percent": 1.5,
            "lipid_ratios": {"helper": 10.0}
        }
        feats = nanoparticle_features(record)
        assert len(feats) == 4, "Expected 4 NP features"
        
        descs = compute_molecular_descriptors("CCO")
        assert len(descs) > 0, "Expected molecular descriptors"
        print(f"  ✓ Extracted {len(feats)} NP features and {len(descs)} molecular descriptors")
        return True
    except Exception as e:
        print(f"  ✗ Feature extraction failed: {e}")
        return False


def test_modeling():
    """Verify model training."""
    print("✓ Testing model training...")
    try:
        from src.models import MLPRegressor, train_model
        
        X = np.random.normal(size=(20, 8))
        y = np.random.normal(size=(20, 3))
        
        model, hist = train_model(X, y, epochs=5, batch_size=4)
        assert len(hist['loss']) == 5, "Expected 5 epoch losses"
        assert hist['loss'][-1] < hist['loss'][0], "Loss should decrease"
        print(f"  ✓ Model trained: initial loss {hist['loss'][0]:.4f} → final {hist['loss'][-1]:.4f}")
        return True
    except Exception as e:
        print(f"  ✗ Model training failed: {e}")
        return False


def test_bo():
    """Verify Bayesian Optimization."""
    print("✓ Testing Bayesian Optimization...")
    try:
        from src.bo import suggest_candidates
        
        X_obs = np.random.normal(size=(5, 8))
        Y_obs = np.random.normal(size=(5, 3))
        
        candidates = suggest_candidates(X_obs, Y_obs, n_candidates=3)
        assert candidates.shape == (3, 8), f"Expected (3, 8), got {candidates.shape}"
        print(f"  ✓ Suggested {candidates.shape[0]} candidates with shape {candidates.shape}")
        return True
    except Exception as e:
        print(f"  ✗ BO test failed: {e}")
        return False


def test_active_learning():
    """Verify active learning loop."""
    print("✓ Testing active learning...")
    try:
        from src.active_learning import active_loop
        
        X_init = np.random.normal(size=(5, 8))
        Y_init = np.random.normal(size=(5, 3))
        
        def evaluator(X):
            return np.random.normal(size=(X.shape[0], 3))
        
        X_final, Y_final = active_loop(X_init, Y_init, evaluator, cycles=2, batch_size=2)
        assert X_final.shape[0] >= X_init.shape[0], "Final X should be larger"
        assert Y_final.shape[0] >= Y_init.shape[0], "Final Y should be larger"
        print(f"  ✓ AL loop completed: {X_init.shape[0]} → {X_final.shape[0]} samples")
        return True
    except Exception as e:
        print(f"  ✗ AL test failed: {e}")
        return False


def main():
    print("\n" + "="*60)
    print("LNP-GMN Platform Verification")
    print("="*60 + "\n")
    
    tests = [
        test_imports,
        test_seed_priors,
        test_features,
        test_modeling,
        test_bo,
        test_active_learning,
    ]
    
    results = []
    for test_fn in tests:
        try:
            result = test_fn()
            results.append(result)
        except Exception as e:
            print(f"✗ Test {test_fn.__name__} crashed: {e}")
            results.append(False)
    
    print("\n" + "="*60)
    print(f"Results: {sum(results)}/{len(results)} tests passed")
    print("="*60 + "\n")
    
    if all(results):
        print("✅ All verifications passed! Platform is ready to use.")
        return 0
    else:
        print("❌ Some verifications failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
