# Contributing to LNP-GMN

We welcome contributions! Here's how to get started.

## Development Setup

```bash
git clone https://github.com/example/lnp-gmn.git
cd lnp-gmn
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running Tests

```bash
pytest tests/ -v
```

## Code Style

- Follow PEP 8
- Use type hints where possible
- Add docstrings to all public functions

## Adding New Features

1. Create a new branch: `git checkout -b feature/my-feature`
2. Implement your feature with tests
3. Run tests: `pytest tests/ -v`
4. Commit and push: `git push origin feature/my-feature`
5. Open a pull request

## Common Extensions

### Adding a New Data Source

Edit `src/data_loader.py`:

```python
def load_pubmed_data(query: str):
    """Fetch LNP formulations from PubMed API."""
    # TODO: implement using biopython or pubmed_central API
    pass
```

### Adding a New Feature Type

Edit `src/features.py`:

```python
def quantum_properties(smiles: str) -> Dict[str, float]:
    """Compute quantum descriptors via RDKit 3D."""
    # TODO: implement
    pass
```

### Adding a New Model

Edit `src/models.py`:

```python
class GaussianProcessRegressor:
    """GP-based multi-output regressor."""
    # TODO: implement using GPyTorch
    pass
```

### Adding BO Variants

Edit `src/bo.py`:

```python
def suggest_candidates_with_constraints(X_obs, Y_obs, constraints, n_candidates=5):
    """Multi-objective BO with manufacturability constraints."""
    # TODO: implement
    pass
```

## Testing Guidelines

- Unit tests in `tests/test_core.py`
- Mock external APIs (PubMed, patent databases)
- Target >80% code coverage

## Documentation

- Update [docs/API.md](docs/API.md) when adding new functions
- Update [docs/QUICKREF.md](docs/QUICKREF.md) for user-facing changes
- Add examples to [notebooks/](notebooks/)

## Legal & Ethics

- All code extracted from public patent literature must be properly attributed
- Commercial use may require licensing
- Do not include proprietary data in repository

## CI/CD

GitHub Actions runs:
- Linting (future: add flake8)
- Unit tests on Python 3.8, 3.9, 3.10
- Example pipeline execution

Push to trigger CI: changes are tested automatically before merge.

## Questions?

Open an issue or discussion thread. We're here to help!
