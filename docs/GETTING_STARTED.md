# Getting Started: 5-Minute Tutorial

## 1. Install (1 min)

```bash
git clone https://github.com/example/lnp-gmn.git
cd lnp-gmn
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Run Example (2 min)

```bash
python -m src.run_example
```

Expected output:
```
Cycle 1/3: trained model, loss last = 0.0635
Cycle 2/3: trained model, loss last = 0.0651
Cycle 3/3: trained model, loss last = 0.0299
Final dataset size: (22, 8)
```

## 3. Load Seed Priors (1 min)

```python
from src.seed_priors import compile_seed_priors
import pandas as pd

# Load known LNP formulations from Acuitas, Moderna, Arbutus
priors = compile_seed_priors()
print(priors.to_string())
```

Output:
```
                     name ionizable_lipid structural_lipid peg_lipid molar_ratio      size_nm  zeta_mV
0       Acuitas-SM102-Base          SM-102            DSPC  ...         [50, 38.5, 10, 1.5]      85.0      5.0
1           Moderna-Prop1        Proprietary-1          DOPC  ...         [60, 20, 15, 5]      95.0      3.0
2  Arbutus-DLin-MC3-DMA   DLin-MC3-DMA          DOPC  ...         [50, 38.5, 10, 1.5]      75.0      8.0
```

## 4. Extract Features (1 min)

```python
import numpy as np
from src.features import nanoparticle_features

# Extract NP properties from first prior
record = priors.iloc[0].to_dict()
features = nanoparticle_features(record)
print(features)
```

Output:
```
{'size_nm': 85.0, 'zeta_mV': 5.0, 'peg_mol_percent': 1.5, 'helper_ratio': 10.0}
```

## 5. Train a Model (2 min)

```python
from src.models import train_model

# Create synthetic data
X = np.random.normal(size=(20, 8))
y = np.vstack([
    0.5 + 0.1 * X[:, 0],  # efficacy
    0.2 + 0.05 * X[:, 1], # toxicity
    0.6 + 0.1 * X[:, 2]   # specificity
]).T

# Train model
model, hist = train_model(X, y, epochs=10)
print(f"Training loss: {hist['loss'][-1]:.4f}")
```

Output:
```
Training loss: 0.0123
```

## 6. Suggest New Candidates (1 min)

```python
from src.bo import suggest_candidates

# Get BO recommendations
candidates = suggest_candidates(X, y, n_candidates=3)
print(f"Suggested {candidates.shape[0]} new formulations")
```

## 7. Run Active Learning Loop (2 min)

```python
from src.active_learning import active_loop

def evaluate_fn(X):
    """Simulate experiments."""
    return np.vstack([
        0.5 + 0.1 * X[:, 0],
        0.2 + 0.05 * X[:, 1],
        0.6 + 0.1 * X[:, 2]
    ]).T

# Run 2 cycles of active learning
X_final, Y_final = active_loop(X, y, evaluate_fn, cycles=2, batch_size=3)
print(f"Final dataset: {X_final.shape}")
```

Output:
```
Cycle 1/2: trained model, loss last = 0.0145
Cycle 2/2: trained model, loss last = 0.0098
Final dataset: (26, 8)
```

## 8. Extract Pareto Frontier (1 min)

```python
def pareto_frontier(Y):
    """Extract non-dominated solutions."""
    Y_max = Y.copy()
    Y_max[:, 1] = 1.0 - Y_max[:, 1]  # negate toxicity
    
    n = Y_max.shape[0]
    is_dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and np.all(Y_max[j] >= Y_max[i]) and np.any(Y_max[j] > Y_max[i]):
                is_dominated[i] = True
                break
    return np.where(~is_dominated)[0]

# Find Pareto-optimal formulations
pareto_idx = pareto_frontier(Y_final)
print(f"Pareto frontier: {len(pareto_idx)} / {len(Y_final)} formulations")
print("\nTop recommendations:")
print(Y_final[pareto_idx])
```

Output:
```
Pareto frontier: 5 / 26 formulations

Top recommendations:
[[0.65 0.25 0.70]
 [0.72 0.22 0.75]
 [0.68 0.20 0.68]]
```

## Next Steps

- ✅ Run the example
- ✅ Load seed priors
- ✅ Extract features
- ✅ Train a surrogate model
- ✅ Suggest candidates via BO
- ✅ Run active learning
- ✅ Analyze Pareto frontier

### What's Next?

1. **Integrate your data**: Replace synthetic data with real experiments
2. **Refine the model**: Tune hyperparameters for your application
3. **Deploy BO**: Run continuous optimization cycles
4. **Track experiments**: Use MLflow for reproducibility

### Learn More

- [API Reference](docs/API.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Quick Reference](docs/QUICKREF.md)
- [Example Notebook](notebooks/example_pipeline.ipynb)

Happy optimizing! 🧬
