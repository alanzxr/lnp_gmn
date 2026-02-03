"""Active learning orchestration for iterative BO-driven experiments.

This module ties together data ingestion, feature computation, model training, candidate suggestion, and simulated evaluation.
"""
from typing import Callable
import numpy as np
from .bo import suggest_candidates
from .models import train_model


def simulate_experiment(X_candidate: np.ndarray, evaluate_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Run (or simulate) experiments on candidates. `evaluate_fn` should accept features and return targets."""
    return evaluate_fn(X_candidate)


def active_loop(X_init: np.ndarray, Y_init: np.ndarray, evaluate_fn: Callable[[np.ndarray], np.ndarray], cycles: int = 5, batch_size: int = 5):
    X_obs = X_init.copy()
    Y_obs = Y_init.copy()

    for cycle in range(cycles):
        # fit surrogate and suggest
        candidates = suggest_candidates(X_obs, Y_obs, n_candidates=batch_size)
        # simulate experiments
        Y_new = simulate_experiment(candidates, evaluate_fn)
        # append
        X_obs = np.vstack([X_obs, candidates]) if X_obs.size else candidates
        Y_obs = np.vstack([Y_obs, Y_new]) if Y_obs.size else Y_new
        # retrain model on aggregated data
        model, hist = train_model(X_obs, Y_obs, epochs=20)
        print(f"Cycle {cycle+1}/{cycles}: trained model, loss last = {hist['loss'][-1]:.4f}")

    return X_obs, Y_obs
