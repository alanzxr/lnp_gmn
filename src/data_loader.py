"""Data ingestion utilities for LNP-GMN.

Functions provided:
- `load_csv_dataset(path)` - load tabular experimental data
- `ingest_paper_text(text)` - placeholder for NLP extraction pipeline
- `load_seed_priors(path)` - load seed priors (CSV/JSON)

These are intentionally lightweight placeholders; extend with parsers (PDF, patent XML, PubMed API) and NLP extraction.
"""
from typing import Dict, Any
import pandas as pd
import json


def load_csv_dataset(path: str) -> pd.DataFrame:
    """Load an experimental dataset (CSV)."""
    return pd.read_csv(path)


def ingest_paper_text(text: str) -> Dict[str, Any]:
    """Placeholder: extract experimental fields from paper/patent text.

    Extend with NLP models (SciSpacy, transformers) to extract lipids, formulations, assay outcomes.
    """
    # TODO: implement NLP extraction pipeline
    return {"raw_text_snippet": text[:500]}


def load_seed_priors(path: str):
    """Load seed priors CSV/JSON with known formulations and outcomes."""
    if path.endswith('.csv'):
        return pd.read_csv(path)
    else:
        with open(path) as f:
            return json.load(f)
