## API Reference

### `src.data_loader`

#### `load_csv_dataset(path: str) -> pd.DataFrame`
Load experimental dataset from CSV.

**Args:**
- `path`: File path to CSV

**Returns:** DataFrame with experimental records

**Example:**
```python
df = load_csv_dataset("data/raw/experiments.csv")
```

---

#### `ingest_paper_text(text: str) -> Dict[str, Any]`
Extract formulation metadata from paper or patent text (placeholder).

**Args:**
- `text`: Text snippet from paper/patent

**Returns:** Dictionary with extracted fields

---

#### `load_seed_priors(path: str) -> Union[pd.DataFrame, dict]`
Load seed priors from CSV or JSON.

**Args:**
- `path`: File path to seed priors (CSV or JSON)

**Returns:** DataFrame or dict with seed formulations

---

### `src.features`

#### `compute_molecular_descriptors(smiles: str) -> Dict[str, float]`
Compute RDKit molecular descriptors for a lipid SMILES string.

**Args:**
- `smiles`: SMILES representation of lipid

**Returns:** Dictionary of descriptors: `MolWt`, `TPSA`, `NumHDonors`, `NumHAcceptors`, `MolLogP`

**Example:**
```python
descs = compute_molecular_descriptors("CCO")  # ethanol
# {'MolWt': 46.04, 'TPSA': 20.23, ...}
```

---

#### `nanoparticle_features(record: Dict[str, Any]) -> Dict[str, float]`
Extract NP-level physicochemical features from experimental record.

**Args:**
- `record`: Dictionary with keys: `size_nm`, `zeta_mV`, `peg_mol_percent`, `lipid_ratios`

**Returns:** Dictionary with NP features

**Example:**
```python
feats = nanoparticle_features({
    "size_nm": 85.0, 
    "zeta_mV": 5.0, 
    "peg_mol_percent": 1.5,
    "lipid_ratios": {"helper": 10.0}
})
# {'size_nm': 85.0, 'zeta_mV': 5.0, 'peg_mol_percent': 1.5, 'helper_ratio': 10.0}
```

---

### `src.models`

#### `class MLPRegressor(nn.Module)`
Multi-output PyTorch MLP for simultaneous prediction of efficacy, toxicity, specificity.

**Constructor Args:**
- `input_dim`: Feature vector dimension
- `hidden`: Hidden layer size (default: 128)
- `output_dim`: Number of targets (default: 3)

**Methods:**
- `forward(x)` - Forward pass, returns (batch_size, output_dim)

**Example:**
```python
model = MLPRegressor(input_dim=8, hidden=128, output_dim=3)
y = model(X)  # X: (batch, 8), y: (batch, 3)
```

---

#### `train_model(X, y, epochs=50, batch_size=32, lr=1e-3) -> Tuple[MLPRegressor, dict]`
Train multi-output surrogate model on observed data.

**Args:**
- `X`: Feature matrix (n_samples, n_features)
- `y`: Target matrix (n_samples, n_targets)
- `epochs`: Training epochs
- `batch_size`: Batch size
- `lr`: Learning rate

**Returns:** Trained model and training history (dict with `loss` list)

**Example:**
```python
model, hist = train_model(X, y, epochs=50)
print(f"Final loss: {hist['loss'][-1]}")
```

---

### `src.bo`

#### `suggest_candidates(X_obs, Y_obs, n_candidates=5) -> np.ndarray`
Suggest new candidate formulations via multi-objective BO (BoTorch fallback).

**Args:**
- `X_obs`: Observed features (n_obs, n_features)
- `Y_obs`: Observed targets (n_obs, n_targets)
- `n_candidates`: Number of candidates to suggest

**Returns:** Candidate features (n_candidates, n_features)

**Example:**
```python
candidates = suggest_candidates(X_obs, Y_obs, n_candidates=5)
# candidates shape: (5, 8)
```

---

### `src.active_learning`

#### `active_loop(X_init, Y_init, evaluate_fn, cycles=5, batch_size=5) -> Tuple[np.ndarray, np.ndarray]`
Run multi-cycle active learning loop: train surrogate → suggest → evaluate → repeat.

**Args:**
- `X_init`: Initial feature matrix
- `Y_init`: Initial target matrix
- `evaluate_fn`: Function to evaluate candidates (returns targets)
- `cycles`: Number of AL cycles
- `batch_size`: Candidates per cycle

**Returns:** Final accumulated data (X_obs, Y_obs)

**Example:**
```python
def evaluator(X):
    # Simulate or run real experiments
    return synthetic_targets(X)

X_final, Y_final = active_loop(X_init, Y_init, evaluator, cycles=3, batch_size=4)
```

---

### `src.seed_priors`

#### `extract_formulation_from_text(text: str) -> Dict[str, Any]`
Parse patent/paper text to extract LNP formulation metadata via regex.

**Args:**
- `text`: Text snippet

**Returns:** Dictionary with extracted: `ionizable_lipids`, `structural_lipids`, `peg_lipids`, `molar_ratios`, `size_nm`, `zeta_mV`

---

#### `compile_seed_priors() -> pd.DataFrame`
Aggregate known seed priors from Acuitas, Moderna, Arbutus.

**Returns:** DataFrame of seed formulations

---

#### `acuitas_seed_priors() -> List[Dict]`
Known Acuitas formulations (from patents).

#### `moderna_seed_priors() -> List[Dict]`
Known Moderna formulations (from patents).

#### `arbutus_seed_priors() -> List[Dict]`
Known Arbutus formulations (from patents).

---

## Workflow Example

```python
import numpy as np
from src.seed_priors import compile_seed_priors
from src.features import nanoparticle_features
from src.models import train_model
from src.active_learning import active_loop

# 1. Load seed priors
priors_df = compile_seed_priors()

# 2. Extract features
X_init = np.array([list(nanoparticle_features(row).values()) for _, row in priors_df.iterrows()])

# 3. Simulate targets (or load real data)
Y_init = np.random.normal(size=(X_init.shape[0], 3))

# 4. Run active learning
def evaluator(X):
    # Placeholder: replace with real experiment evaluator
    return np.random.normal(size=(X.shape[0], 3))

X_final, Y_final = active_loop(X_init, Y_init, evaluator, cycles=5, batch_size=3)

# 5. Extract Pareto frontier (see notebook for details)
```
