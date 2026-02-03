# LNP-GMN: LNP Formulation Prediction & Optimization Platform

**A full-stack research platform for predicting and optimizing lipid nanoparticle (LNP) formulations for in vivo mRNA delivery.**

Targets: CAR-T generation in vivo, CAR-DC generation in vivo, personalized cancer mRNA vaccines.

## Features

- **Data Ingestion**: CSVs, patent/paper text extraction, seed priors from Moderna/Acuitas/Arbutus.
- **Feature Engineering**: RDKit molecular descriptors, physicochemical NP properties (size, zeta, PEG %).
- **Surrogate Models**: Multi-output PyTorch regressors for (efficacy, toxicity, specificity).
- **Bayesian Optimization**: Multi-objective BO with BoTorch, random fallback.
- **Active Learning Loop**: Iterative acquisition, candidate evaluation, model refinement.
- **Pareto Frontier**: Extract non-dominated formulations across all objectives.

## Repository Structure

```
lnp_gmn/
├── src/
│   ├── data_loader.py         # CSV, patent text, seed prior loaders
│   ├── features.py            # Molecular & NP descriptors
│   ├── models.py              # PyTorch surrogate modeling
│   ├── bo.py                  # Multi-objective Bayesian Optimization
│   ├── active_learning.py     # AL orchestration
│   ├── seed_priors.py         # Patent-derived formulation priors
│   └── run_example.py         # Minimal runnable example
├── notebooks/
│   └── example_pipeline.ipynb  # End-to-end walkthrough
├── tests/
│   └── test_core.py           # Unit tests
├── data/
│   ├── raw/                   # Raw datasets
│   └── processed/             # Feature matrices
├── docs/
│   ├── ROADMAP.md             # Development roadmap
│   └── API.md                 # API documentation (TODO)
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Quick Start

### Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run Example

```bash
python -m src.run_example
```

This runs a 3-cycle active learning loop with synthetic data.

### Run Tests

```bash
pytest tests/ -v
```

### Jupyter Notebook

```bash
jupyter notebook notebooks/example_pipeline.ipynb
```

## Key Modules

### `data_loader.py`
- `load_csv_dataset()` - Load experimental data
- `ingest_paper_text()` - Extract formulations from paper/patent text (placeholder)
- `load_seed_priors()` - Load known formulations

### `features.py`
- `compute_molecular_descriptors(smiles)` - RDKit-based lipid descriptors
- `nanoparticle_features(record)` - NP physchem properties (size, zeta, PEG %)

### `models.py`
- `MLPRegressor` - Multi-output PyTorch network
- `train_model(X, y)` - Joint training on (efficacy, toxicity, specificity)

### `bo.py`
- `suggest_candidates()` - Multi-objective BO candidate acquisition with BoTorch fallback

### `active_learning.py`
- `active_loop()` - Orchestrate iterative cycles of model training, candidate suggestion, and evaluation

### `seed_priors.py`
- `extract_formulation_from_text()` - Parse patent/paper snippets
- `compile_seed_priors()` - Aggregate known formulations from Moderna, Acuitas, Arbutus
- `acuitas_seed_priors()`, `moderna_seed_priors()`, `arbutus_seed_priors()` - Patent-derived libraries

## Workflow

1. **Initialize** with seed priors or historical data.
2. **Extract features** from lipid/NP properties.
3. **Train surrogate** on observed efficacy, toxicity, specificity.
4. **Suggest candidates** via multi-objective BO.
5. **Evaluate** new candidates (simulation or wet-lab).
6. **Refine model** with new data and repeat.
7. **Extract Pareto frontier** of non-dominated formulations.

## Design Notes

- **Modular**: Each stage (data, features, model, BO, AL) is independent and testable.
- **Extensible**: Plug in different models, BO kernels, or evaluation functions.
- **Production-ready**: CI/CD via GitHub Actions, unit tests, PyTorch-based scalability.
- **Research-grade**: Full pipeline from patent data to optimized formulations.

## Next Steps

- [ ] Integrate wet-lab experiment management (MLflow, W&B)
- [ ] Add PDF parsing for patent documents (PyPDF, pdfplumber)
- [ ] Extend to molecular generation models (generative models for new lipids)
- [ ] Pareto frontier visualization (3D, interactive)
- [ ] Toxicity prediction refinement (in vivo data integration)

## Citation & Acknowledgments

Seed priors extracted from public patent literature:
- Acuitas Therapeutics patents (ionizable lipids)
- Moderna patents (formulation strategies)
- Arbutus Biopharma patents (NP engineering)

**Legal Notice**: This platform is for research and educational purposes. Commercial use of patented information requires proper licensing.

## License

MIT
