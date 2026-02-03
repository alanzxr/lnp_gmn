# LNP-GMN: Quick Reference

## Installation

```bash
git clone https://github.com/example/lnp-gmn.git
cd lnp-gmn
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Commands

| Task | Command |
|------|---------|
| Run example | `python -m src.run_example` |
| Run tests | `pytest tests/ -v` |
| Run notebook | `jupyter notebook notebooks/example_pipeline.ipynb` |
| Install for dev | `pip install -e ".[dev]"` |

## Module Cheat Sheet

### 1. Load Data
```python
from src.seed_priors import compile_seed_priors
from src.data_loader import load_csv_dataset

priors = compile_seed_priors()
data = load_csv_dataset("data/raw/experiments.csv")
```

### 2. Extract Features
```python
from src.features import nanoparticle_features, compute_molecular_descriptors

np_feats = nanoparticle_features(record)
mol_descs = compute_molecular_descriptors("CCO")
```

### 3. Train Model
```python
from src.models import train_model
import numpy as np

X = np.random.normal(size=(100, 8))
y = np.random.normal(size=(100, 3))
model, hist = train_model(X, y, epochs=50)
```

### 4. Bayesian Optimization
```python
from src.bo import suggest_candidates

candidates = suggest_candidates(X_obs, Y_obs, n_candidates=5)
```

### 5. Active Learning Loop
```python
from src.active_learning import active_loop

def evaluator(X):
    # Simulate or run experiments
    return model.predict(X)

X_final, Y_final = active_loop(X_init, Y_init, evaluator, cycles=5, batch_size=3)
```

### 6. Pareto Analysis
```python
from notebooks.example_pipeline import pareto_frontier

pareto_idx = pareto_frontier(Y_final)
best_formulations = X_final[pareto_idx]
```

## File Structure Reminder

```
lnp_gmn/
├── src/
│   ├── data_loader.py         # Data ingestion
│   ├── features.py            # Feature engineering
│   ├── models.py              # PyTorch models
│   ├── bo.py                  # Bayesian Optimization
│   ├── active_learning.py     # AL orchestration
│   ├── seed_priors.py         # Patent priors
│   └── run_example.py         # Runnable example
├── notebooks/
│   └── example_pipeline.ipynb  # Full walkthrough
├── tests/
│   └── test_core.py           # Unit tests
├── docs/
│   ├── API.md                 # API reference
│   ├── ARCHITECTURE.md        # Design docs
│   └── ROADMAP.md             # Roadmap
└── README.md
```

## Typical Workflow

```
1. Load seed priors (Acuitas/Moderna/Arbutus)
        ↓
2. Extract NP features (size, zeta, PEG %)
        ↓
3. Initialize with synthetic targets
        ↓
4. Train surrogate MLP
        ↓
5. Suggest candidates via multi-objective BO
        ↓
6. Evaluate candidates (sim or wet-lab)
        ↓
7. Retrain model with new data
        ↓
8. Repeat 5-7 for N cycles
        ↓
9. Extract Pareto frontier
        ↓
10. Recommend top formulations
```

## Key Hyperparameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| Model hidden size | 128 | Increase for complex patterns |
| Learning rate | 1e-3 | Adam optimizer |
| Training epochs | 50 | Early stopping recommended |
| Batch size | 32 | GPU memory dependent |
| BO cycles | 5 | Increase for thorough search |
| Candidates/cycle | 5 | Trade-off between cost & coverage |

## Troubleshooting

| Issue | Fix |
|-------|-----|
| RDKit import error | `pip install rdkit-pypi` |
| BoTorch not working | Falls back to random search |
| GPU out of memory | Reduce batch size or model hidden size |
| Tests fail | Check PyTorch/BoTorch versions align |

## Next Steps

- [ ] Add wet-lab experiment management (MLflow)
- [ ] Implement PDF parsing for patents
- [ ] Add molecular generation models
- [ ] Calibrate on real in vivo data
- [ ] Optimize for manufacturing constraints

## References

- **BoTorch**: https://botorch.org/
- **PyTorch**: https://pytorch.org/
- **Acuitas Patents**: [Patent search]
- **Moderna Patents**: [Patent search]

## Contact & Support

For issues, feature requests, or contributions, please open a GitHub issue or PR.
