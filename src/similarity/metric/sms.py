"""Local sigma-profile similarity kernel."""

from __future__ import annotations
import numpy as np

_SMS_A = 0.02533
_SMS_B = 3.50
_SMS_C = 99.60
_SMS_BIN_TOL = 1e-12


class SMS:
    """Sigma Match Similarity (SMS)"""

    def __init__(self, sigma_grid: np.ndarray):
        self.set_sigma_grid(sigma_grid)

    def set_sigma_grid(self, sigma_grid: np.ndarray) -> None:
        sg = np.asarray(sigma_grid, dtype=float).ravel()
        self.sigma_grid = sg
        idx = np.arange(sg.size)

        pos = idx[sg >= 0.0]
        self.pos_indices = pos[np.argsort(sg[pos])[::-1]]

        neg = idx[sg < 0.0]
        self.neg_indices = neg[np.argsort(sg[neg])]

        self.self_weights = np.ascontiguousarray(1.0 + _SMS_C * (sg**2))

        sigma_sum_sq = (sg[:, None] + sg[None, :]) ** 2
        sigma_diff_sq = (sg[:, None] - sg[None, :]) ** 2
        weight_term = 1.0 + (_SMS_C / 4.0) * sigma_sum_sq
        tolerance_modifier = 1.0 + (_SMS_B / 4.0) * sigma_sum_sq
        self.kernel = np.ascontiguousarray(
            weight_term * np.exp(-(sigma_diff_sq * tolerance_modifier) / (_SMS_A**2))
        )

    def _raw_match_one_polarity(
        self,
        p1: np.ndarray,
        p2: np.ndarray,
        idx_list: np.ndarray,
    ) -> float:
        """Greedy matching for one polarity (positive or negative)."""

        score = 0.0
        k_mat = self.kernel
        tol = _SMS_BIN_TOL

        i = 0
        j = 0
        rem1 = 0.0
        rem2 = 0.0
        idx1 = 0
        idx2 = 0

        n = len(idx_list)

        while i < n and j < n:
            if rem1 <= tol:
                idx1 = idx_list[i]
                rem1 = p1[idx1]
                if rem1 <= tol:
                    i += 1
                    continue

            if rem2 <= tol:
                idx2 = idx_list[j]
                rem2 = p2[idx2]
                if rem2 <= tol:
                    j += 1
                    continue

            match_area = rem1 if rem1 < rem2 else rem2
            score += match_area * k_mat[idx1, idx2]

            rem1 -= match_area
            rem2 -= match_area

            if rem1 <= tol:
                i += 1
            if rem2 <= tol:
                j += 1

        return score

    def _raw_similarity_1d(self, p1: np.ndarray, p2: np.ndarray) -> float:
        """Raw SMS score for 1D arrays."""

        total = 0.0
        if self.pos_indices.size:
            total += self._raw_match_one_polarity(p1, p2, self.pos_indices)
        if self.neg_indices.size:
            total += self._raw_match_one_polarity(p1, p2, self.neg_indices)
        return total

    def _normalize_raw(
        self,
        sms_0: float,
        self1: float,
        self2: float,
    ) -> float:
        """Normalize a raw SMS score using two self-similarities."""

        denom = max(self1, self2)
        if denom <= 0.0:
            return 0.0
        return sms_0 / denom

    def self_similarity(self, profile: np.ndarray) -> float:
        """Analytic self-similarity SMS(profile, profile)."""
        p = np.asarray(profile, dtype=float).ravel()
        return float(np.dot(p, self.self_weights))

    def similarity(self, profile1: np.ndarray, profile2: np.ndarray) -> float:
        """Final normalized SMS similarity in [0, 1]."""
        p1 = np.asarray(profile1, dtype=float).ravel()
        p2 = np.asarray(profile2, dtype=float).ravel()
        sms_0 = self._raw_similarity_1d(p1, p2)
        self1 = float(np.dot(p1, self.self_weights))
        self2 = float(np.dot(p2, self.self_weights))
        return self._normalize_raw(sms_0, self1, self2)
