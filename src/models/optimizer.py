"""Action optimizer: selects the action maximizing E[P(approval | features, action)].

Uses single-pass tiled inference — avoids looping over actions per row by tiling
the feature matrix N × |actions| times, calling predict_proba once, then
reshaping to (N, |actions|) and taking argmax. This is ~|actions|x more
efficient than the naive loop and is the standard pattern for counterfactual
optimization under a fixed model.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from src.models.base_model import BaseApprovalModel

ACTIONS = ["direct", "fallback_a", "fallback_b", "retry_with_delay"]
ACTION_COLS = [f"action_{a}" for a in ACTIONS]


class ActionOptimizer:
    def __init__(self, model: BaseApprovalModel, actions: List[str] = ACTIONS):
        self.model = model
        self.actions = actions

    def _build_action_features(self, base_row: pd.DataFrame, action: str) -> pd.DataFrame:
        """Return a copy of base_row with action dummy columns set for `action`."""
        row = base_row.copy()
        for col in ACTION_COLS:
            if col in row.columns:
                row[col] = 0
        col = f"action_{action}"
        if col in row.columns:
            row[col] = 1
        return row

    def optimize(self, base_features: pd.DataFrame) -> Dict:
        """Single-row optimization. Returns best action and probability breakdown."""
        results = {}
        for action in self.actions:
            feats = self._build_action_features(base_features, action)
            prob = float(self.model.predict_proba(feats)[0])
            results[action] = prob
        best_action = max(results, key=lambda a: results[a])
        return {
            "best_action": best_action,
            "best_prob": results[best_action],
            "all_action_probs": results,
        }

    def optimize_batch(self, base_features: pd.DataFrame) -> pd.DataFrame:
        """Vectorized batch optimization via single-pass tiled inference.

        Tiles feature matrix (N, F) → (N×|actions|, F), runs one predict_proba
        call, reshapes to (N, |actions|), argmax → best action per row.
        """
        n = len(base_features)
        n_actions = len(self.actions)
        tiled_rows = []
        for action in self.actions:
            block = base_features.copy()
            for col in ACTION_COLS:
                if col in block.columns:
                    block[col] = 0
            col = f"action_{action}"
            if col in block.columns:
                block[col] = 1
            tiled_rows.append(block)

        tiled = pd.concat(tiled_rows, ignore_index=True)
        all_probs = self.model.predict_proba(tiled)  # (N × n_actions,)
        prob_matrix = all_probs.reshape(n_actions, n).T  # (N, n_actions)

        best_idx = np.argmax(prob_matrix, axis=1)
        results = pd.DataFrame(
            {
                "best_action": [self.actions[i] for i in best_idx],
                "best_prob": prob_matrix[np.arange(n), best_idx],
            }
        )
        for j, action in enumerate(self.actions):
            results[f"prob_{action}"] = prob_matrix[:, j]

        return results
