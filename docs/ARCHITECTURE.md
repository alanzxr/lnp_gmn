## Design Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────┐
│                  LNP-GMN Platform                       │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌──────────────┐    ┌──────────────┐                 │
│  │ Data Layer   │───▶│ Feature Eng. │                 │
│  └──────────────┘    └──────────────┘                 │
│   • CSV loading       • RDKit descriptors              │
│   • Patent parsing    • NP physchem                    │
│   • Seed priors       • Normalization                  │
│                                                         │
│                          │                              │
│                          ▼                              │
│  ┌──────────────────────────────────────────────┐     │
│  │           Surrogate Model (PyTorch)          │     │
│  │  ▶ Multi-output MLP: [efficacy, toxicity]   │     │
│  │  ▶ Trained on (X, Y) with MSE loss          │     │
│  └──────────────────────────────────────────────┘     │
│                          │                              │
│                ┌─────────┴─────────┐                   │
│                │                   │                   │
│                ▼                   ▼                   │
│         ┌────────────┐      ┌──────────────┐         │
│         │ Bayesian   │      │ Active       │         │
│         │Optimization│      │Learning Loop │         │
│         ├────────────┤      ├──────────────┤         │
│         │• BoTorch   │      │• Candidate   │         │
│         │• GPyTorch  │      │  suggestion  │         │
│         │• Multi-obj │      │• Evaluation  │         │
│         │ qEHVI      │      │• Retraining  │         │
│         └────────────┘      └──────────────┘         │
│                │                   │                   │
│                └─────────┬─────────┘                   │
│                          ▼                              │
│         ┌──────────────────────────────┐              │
│         │  Pareto Frontier Extraction  │              │
│         │  • Dominance analysis        │              │
│         │  • Multi-objective ranking   │              │
│         └──────────────────────────────┘              │
│                          │                              │
│                          ▼                              │
│         ┌──────────────────────────────┐              │
│         │  Visualization & Reporting   │              │
│         │  • 2D/3D Pareto plots        │              │
│         │  • Optimization history      │              │
│         │  • Formulation recommendations│             │
│         └──────────────────────────────┘              │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

### Data Flow

1. **Initialization**: Load seed priors + optional historical data
2. **Feature Extraction**: Convert formulations → feature vectors
3. **Model Training**: Fit surrogate on available (X, Y)
4. **Candidate Suggestion**: Use BO to identify promising unexplored regions
5. **Evaluation**: Simulate or run wet-lab experiments on candidates
6. **Data Aggregation**: Append new (X, Y) to dataset
7. **Iteration**: Repeat steps 3-6 for N cycles
8. **Analysis**: Extract Pareto frontier and recommend top formulations

### Multi-Objective Formulation

**Minimize**:
- Toxicity (off-target organ distribution, immune activation)
- Manufacturing cost (future extension)

**Maximize**:
- Efficacy (target tissue delivery, protein/mRNA expression)
- Specificity (tumor selectivity, CAR-T/DC infiltration)

The multi-objective problem is formulated as:

$$\text{Pareto-optimize}: (\text{efficacy}, \text{-toxicity}, \text{specificity})$$

Implemented via:
- **BoTorch qExpectedHypervolumeImprovement (qEHVI)**: Selects candidates expected to improve the Pareto front hypervolume
- **Reference point**: Set slightly below worst observed values

### Surrogate Model

**Architecture**: Multi-output MLP
```
Input (8 dims)
   ↓ [Linear + ReLU]
Hidden (128)
   ↓ [Linear + ReLU]
Hidden (64)
   ↓ [Linear]
Output (3 dims): [efficacy, toxicity, specificity]
```

**Training**: Adam optimizer, MSE loss, early stopping on validation data (future)

### Seed Priors Integration

Patent-derived formulations are loaded as warm-start data:

```python
priors_df = compile_seed_priors()
# Columns: name, ionizable_lipid, structural_lipid, peg_lipid, molar_ratio, size_nm, zeta_mV
```

Each prior is converted to feature vector:
```python
features = nanoparticle_features(row)
# [size_nm, zeta_mV, peg_mol_percent, helper_ratio]
```

### Extension Points

1. **Data Layer**: Add PDF parsing (PyPDF, pdfplumber), PubMed API, proprietary databases
2. **Features**: Expand to ECFP fingerprints, quantum properties, graph neural networks
3. **Models**: Swap MLP for Gaussian Process, neural processes, generative models
4. **BO**: Add constraints (manufacturability, stability), scalarization methods (e.g., Tchebycheff)
5. **Evaluation**: Plug in molecular dynamics, cell-based assays, in vivo models
6. **Tracking**: MLflow, Weights & Biases for experiment management

### Production Considerations

- **Scalability**: PyTorch on GPU for large-scale optimization
- **Reproducibility**: Seed management, dataset versioning (DVC)
- **Validation**: Cross-validation splits, calibration metrics
- **Safety**: Toxicity bounds, constraint handling
- **Documentation**: Experiment logs, model card, data card
