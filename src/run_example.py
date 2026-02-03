"""Minimal runnable example showing data flow: features -> model -> BO -> active loop.

This example uses random synthetic data and a simple simulated evaluator.
"""
import numpy as np
from .active_learning import active_loop


def synthetic_evaluator(X: np.ndarray) -> np.ndarray:
    # X: (n, d) -> returns (n, 3) targets: [efficacy (higher), toxicity (lower), specificity (higher)]
    eff = (np.tanh(X.sum(axis=1)) + 1.0) / 2.0
    tox = np.clip(1.0 - (X[:, 0] * 0.1 + 0.5 * np.sin(X[:, 1])), 0.0, 1.0)
    spec = (np.cos(X.sum(axis=1)) + 1.0) / 2.0
    return np.vstack([eff, tox, spec]).T


def main():
    # synthetic initial dataset
    X_init = np.random.normal(size=(10, 8))
    Y_init = synthetic_evaluator(X_init)

    X_final, Y_final = active_loop(X_init, Y_init, synthetic_evaluator, cycles=3, batch_size=4)
    print('Final dataset size:', X_final.shape)

if __name__ == '__main__':
    main()
