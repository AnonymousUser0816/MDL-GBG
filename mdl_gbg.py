"""
    Reference implementation of MDL-GBG.
    Title: MDL-GBG: A Non-parametric and Interpretable Granular-Ball Generation Method for Clustering
    Author: Zeqiang Xian
    Email: xianzeqiang@gnnu.edu.cn; xianzeqiang@126.com
    Date: 2026/2/13 17:35:52
    Version: 4.0
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import MinMaxScaler

EPS = 1e-12
LOG_2PI = math.log(2.0 * math.pi)


@dataclass
class Ball:
    """Granular ball container."""

    data: np.ndarray
    level: int = 0
    ball_id: Optional[int] = None
    metadata: Dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data, dtype=float)
        if self.data.ndim != 2:
            raise ValueError("Ball.data must be a 2D array")
        if len(self.data) == 0:
            raise ValueError("Ball.data must be non-empty")

    @property
    def n(self) -> int:
        return int(self.data.shape[0])

    @property
    def d(self) -> int:
        return int(self.data.shape[1])

    @property
    def center(self) -> np.ndarray:
        return self.data.mean(axis=0)

    @property
    def radius(self) -> float:
        c = self.center
        return float(np.max(np.linalg.norm(self.data - c, axis=1)))


class MDLGBG:
    """
    Minimum Description Length based Granular-Ball Generation.

    The algorithm compares three local explanation models for each ball B:
      M1: single ball
      M2: two-ball split
      M3: core ball + residual shell

    The minimum-length model determines whether the current ball is retained or regenerated.
    """

    def __init__(
        self,
        *,
        scale_data: bool = True,
        min_ball_size: Optional[int] = None,
        max_split_candidates: Optional[int] = None,
        max_residual_candidates: Optional[int] = None,
        background_scale: Optional[float] = None,
    ) -> None:
        self.scale_data = bool(scale_data)
        self.min_ball_size = min_ball_size
        self.max_split_candidates = max_split_candidates
        self.max_residual_candidates = max_residual_candidates
        self.background_scale = background_scale

        self.original_n_: Optional[int] = None
        self.scaler_: Optional[MinMaxScaler] = None
        self.global_data_: Optional[np.ndarray] = None
        self.stable_balls_: List[Ball] = []
        self.residual_pool_: List[np.ndarray] = []
        self.history_: List[Dict] = []
        self.assignments_: Optional[np.ndarray] = None
        self.background_log_volume_: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray) -> "MDLGBG":
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if len(X) < 2:
            raise ValueError("X must contain at least 2 points")
        if X.shape[1] < 1:
            raise ValueError("X must contain at least one feature")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or infinite values")

        self.original_n_ = X.shape[0]

        if self.scale_data:
            self.scaler_ = MinMaxScaler(feature_range=(0, 1))
            Xw = self.scaler_.fit_transform(X)
        else:
            self.scaler_ = None
            Xw = X.copy()

        self.global_data_ = Xw
        self.stable_balls_ = []
        self.residual_pool_ = []
        self.history_ = []
        self.assignments_ = None
        self.background_log_volume_ = self._compute_background_log_volume(Xw)

        initial_balls = self._initialize_balls(Xw)
        queue = deque(Ball(b, level=0, ball_id=i) for i, b in enumerate(initial_balls))
        next_ball_id = len(queue)

        while queue:
            ball = queue.popleft()
            result = self._evaluate_ball(ball)
            self.history_.append(result)
            model = result["winner"]

            if model == "M1":
                self.stable_balls_.append(ball)
            elif model == "M2":
                y1, y2 = result["best_split"]
                queue.append(
                    Ball(
                        y1,
                        level=ball.level + 1,
                        ball_id=next_ball_id,
                        metadata={"parent": ball.ball_id, "model": "M2"},
                    )
                )
                next_ball_id += 1
                queue.append(
                    Ball(
                        y2,
                        level=ball.level + 1,
                        ball_id=next_ball_id,
                        metadata={"parent": ball.ball_id, "model": "M2"},
                    )
                )
                next_ball_id += 1
            elif model == "M3":
                core, residual = result["best_core"], result["best_residual"]
                queue.append(
                    Ball(
                        core,
                        level=ball.level + 1,
                        ball_id=next_ball_id,
                        metadata={"parent": ball.ball_id, "model": "M3"},
                    )
                )
                next_ball_id += 1
                if residual is not None and len(residual) > 0:
                    self.residual_pool_.append(np.asarray(residual, dtype=float))
            else:
                self.stable_balls_.append(ball)

        self._postprocess_residuals()
        self.assignments_ = self.predict(X)
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        if self.assignments_ is None:
            raise RuntimeError("fit_predict failed to generate assignments")
        return self.assignments_

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.stable_balls_:
            raise RuntimeError("Model is not fitted yet")

        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if self.global_data_ is not None and X.shape[1] != self.global_data_.shape[1]:
            raise ValueError("X has a different number of features from the fitted data")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or infinite values")

        if self.scaler_ is not None:
            Xw = self.scaler_.transform(X)
        else:
            Xw = X

        centers = np.vstack([b.center for b in self.stable_balls_])
        return self._nearest_center_labels(Xw, centers)

    def get_stable_balls(self, inverse_transform: bool = True) -> List[np.ndarray]:
        """Return copies of the final stable granular balls."""
        balls = [ball.data.copy() for ball in self.stable_balls_]
        if inverse_transform and self.scaler_ is not None:
            return [self.scaler_.inverse_transform(ball) for ball in balls]
        return balls

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    def _initialize_balls(self, X: np.ndarray) -> List[np.ndarray]:
        balls = [np.asarray(X, dtype=float)]
        target_k = max(1, int(math.sqrt(len(X))))

        while len(balls) < target_k:
            idx = int(np.argmax([self._single_ball_length(b) for b in balls]))
            parent = balls.pop(idx)
            if len(parent) < max(self._n_min(parent) * 2, 6):
                balls.append(parent)
                break
            left, right = self._split_farthest(parent)
            if len(left) == 0 or len(right) == 0:
                balls.append(parent)
                break
            balls.extend([left, right])
        return balls

    # ------------------------------------------------------------------
    # MDL local evaluation
    # ------------------------------------------------------------------
    def _evaluate_ball(self, ball: Ball) -> Dict:
        X = ball.data
        n, d = X.shape
        n_min = self._n_min(X)
        l1 = self._single_ball_length(X)

        l2 = math.inf
        best_split = None
        if n >= 2 * n_min:
            l2, best_split = self._best_two_ball_length(X, n_min=n_min)

        l3 = math.inf
        best_core = None
        best_residual = None
        if n >= n_min + 1:
            l3, best_core, best_residual = self._best_core_residual_length(X, n_min=n_min)

        costs = {"M1": l1, "M2": l2, "M3": l3}
        winner = min(costs, key=costs.get)

        return {
            "ball_id": ball.ball_id,
            "level": ball.level,
            "n": n,
            "d": d,
            "L1": l1,
            "L2": l2,
            "L3": l3,
            "winner": winner,
            "best_split": best_split,
            "best_core": best_core,
            "best_residual": best_residual,
        }

    def _single_ball_length(self, Y: np.ndarray) -> float:
        Y = np.asarray(Y, dtype=float)
        n, d = Y.shape
        if n == 0:
            return math.inf
        s, ss = self._sum_and_sumsq(Y)
        sq = self._sse_from_stats(n, s, ss)
        return self._single_ball_length_from_sse(n, d, sq)

    def _best_two_ball_length(
        self, X: np.ndarray, *, n_min: int
    ) -> Tuple[float, Optional[Tuple[np.ndarray, np.ndarray]]]:
        n, d = X.shape
        if n < 2 * n_min:
            return math.inf, None

        Xs = self._sort_by_first_principal_direction(X)
        valid_ks = np.arange(n_min, n - n_min + 1, dtype=int)
        if self.max_split_candidates is not None and len(valid_ks) > self.max_split_candidates:
            valid_ks = np.asarray(self._downsample_int_list(valid_ks.tolist(), self.max_split_candidates), dtype=int)

        if len(valid_ks) == 0:
            return math.inf, None

        prefix_sum, prefix_sumsq = self._prefix_stats(Xs)
        total_sum = prefix_sum[-1]
        total_sumsq = float(prefix_sumsq[-1])

        left_sum = prefix_sum[valid_ks - 1]
        left_sumsq = prefix_sumsq[valid_ks - 1]
        right_sum = total_sum - left_sum
        right_sumsq = total_sumsq - left_sumsq

        n1 = valid_ks.astype(float)
        n2 = (n - valid_ks).astype(float)

        sq1 = self._sse_from_stats_vectorized(n1, left_sum, left_sumsq)
        sq2 = self._sse_from_stats_vectorized(n2, right_sum, right_sumsq)

        l_left = self._single_ball_length_from_sse_array(n1, d, sq1)
        l_right = self._single_ball_length_from_sse_array(n2, d, sq2)

        p1 = n1 / float(n)
        p2 = n2 / float(n)
        part_cost = -float(n) * (p1 * np.log(p1) + p2 * np.log(p2))

        costs = part_cost + l_left + l_right
        best_pos = int(np.argmin(costs))
        best_k = int(valid_ks[best_pos])
        return float(costs[best_pos]), (Xs[:best_k], Xs[best_k:])

    def _best_core_residual_length(
        self,
        X: np.ndarray,
        *,
        n_min: int,
    ) -> Tuple[float, Optional[np.ndarray], Optional[np.ndarray]]:
        n, d = X.shape
        center = X.mean(axis=0)
        order = np.argsort(np.sum((X - center) ** 2, axis=1))
        Xs = X[order]

        max_m = n - n_min
        if max_m <= 0:
            return math.inf, None, None

        m_candidates = np.asarray(self._sample_residual_candidate_sizes(max_m), dtype=int)
        if len(m_candidates) == 0:
            return math.inf, None, None

        core_sizes = n - m_candidates
        prefix_sum, prefix_sumsq = self._prefix_stats(Xs)
        core_sum = prefix_sum[core_sizes - 1]
        core_sumsq = prefix_sumsq[core_sizes - 1]
        sq_core = self._sse_from_stats_vectorized(core_sizes.astype(float), core_sum, core_sumsq)
        core_costs = self._single_ball_length_from_sse_array(core_sizes.astype(float), d, sq_core)

        full_center = center
        base_full_radius = math.sqrt(max(float(np.max(np.sum((X - full_center) ** 2, axis=1))), EPS))
        scale = 2.0 if self.background_scale is None else float(self.background_scale)
        idx_cost = math.log(max(n, 2))

        best_cost = math.inf
        best_k: Optional[int] = None

        for pos, k in enumerate(core_sizes):
            k_int = int(k)
            if k_int < n_min:
                continue

            c = core_sum[pos] / float(k_int)
            centered = Xs[:k_int] - c
            core_radius = math.sqrt(max(float(np.max(np.sum(centered * centered, axis=1))), EPS))

            full_radius = max(base_full_radius, core_radius + EPS)
            outer_radius = max(full_radius * scale, core_radius + EPS)
            log_v_outer = self._ball_volume(outer_radius, d)
            log_v_core = self._ball_volume(core_radius, d)

            if log_v_core >= log_v_outer:
                residual_cost = math.log(EPS)
            else:
                diff = math.exp(log_v_core - log_v_outer)
                diff = min(max(diff, 0.0), 1.0 - 1e-15)
                residual_cost = log_v_outer + math.log1p(-diff)

            m = n - k_int
            total = float(core_costs[pos]) + float(m) * residual_cost + idx_cost
            if total < best_cost:
                best_cost = total
                best_k = k_int

        if best_k is None:
            return math.inf, None, None

        return float(best_cost), Xs[:best_k], Xs[best_k:]

    def _residual_shell_length(self, core: np.ndarray, full_ball: np.ndarray) -> float:
        d = full_ball.shape[1]
        core_center = core.mean(axis=0)
        full_center = full_ball.mean(axis=0)

        core_radius = max(float(np.max(np.linalg.norm(core - core_center, axis=1))), EPS)
        full_radius = max(float(np.max(np.linalg.norm(full_ball - full_center, axis=1))), core_radius + EPS)
        scale = 2.0 if self.background_scale is None else float(self.background_scale)
        outer_radius = max(full_radius * scale, core_radius + EPS)

        log_v_outer = self._ball_volume(outer_radius, d)
        log_v_core = self._ball_volume(core_radius, d)

        if log_v_core >= log_v_outer:
            return float(math.log(EPS))

        diff = math.exp(log_v_core - log_v_outer)
        diff = min(max(diff, 0.0), 1.0 - 1e-15)
        log_shell_volume = log_v_outer + math.log1p(-diff)
        return float(log_shell_volume)

    # ------------------------------------------------------------------
    # Residual post-processing
    # ------------------------------------------------------------------
    def _postprocess_residuals(self) -> None:
        if not self.residual_pool_:
            return
        if not self.stable_balls_:
            for residual in self.residual_pool_:
                self.stable_balls_.append(Ball(residual, level=0, metadata={"from_residual": True}))
            self.residual_pool_ = []
            return

        stats = []
        for ball in self.stable_balls_:
            n, d = ball.data.shape
            s, ss = self._sum_and_sumsq(ball.data)
            old_sse = self._sse_from_stats(n, s, ss)
            old_cost = self._single_ball_length_from_sse(n, d, old_sse)
            stats.append({"n": n, "d": d, "sum": s, "sumsq": ss, "cost": old_cost, "add": []})

        new_points: List[np.ndarray] = []
        bg_cost = self.background_log_volume_

        for residual in self.residual_pool_:
            residual = np.asarray(residual, dtype=float)
            for x in residual:
                best_label = None
                best_cost = math.inf
                x_sq = float(np.dot(x, x))

                for idx, st in enumerate(stats):
                    n_new = st["n"] + 1
                    sum_new = st["sum"] + x
                    sumsq_new = st["sumsq"] + x_sq
                    sse_new = self._sse_from_stats(n_new, sum_new, sumsq_new)
                    new_cost = self._single_ball_length_from_sse(n_new, st["d"], sse_new)
                    delta = new_cost - st["cost"]
                    if delta < best_cost:
                        best_cost = delta
                        best_label = idx

                if best_label is not None and best_cost < bg_cost:
                    st = stats[best_label]
                    st["add"].append(x)
                    st["n"] += 1
                    st["sum"] = st["sum"] + x
                    st["sumsq"] += x_sq
                    st["cost"] += best_cost
                else:
                    new_points.append(x)

        for ball, st in zip(self.stable_balls_, stats):
            if st["add"]:
                ball.data = np.vstack([ball.data, np.asarray(st["add"], dtype=float)])

        if new_points:
            self.stable_balls_.append(Ball(np.vstack(new_points), level=0, metadata={"noise_like": True}))
        self.residual_pool_ = []

    def _best_destination_for_residual_point(self, x: np.ndarray) -> Tuple[Optional[int], float]:
        best_label = None
        best_cost = math.inf
        for idx, ball in enumerate(self.stable_balls_):
            old_cost = self._single_ball_length(ball.data)
            new_cost = self._single_ball_length(np.vstack([ball.data, x]))
            delta = new_cost - old_cost
            if delta < best_cost:
                best_cost = delta
                best_label = idx
        return best_label, float(best_cost)

    def _background_cost_for_point(self, x: np.ndarray) -> float:
        return float(self.background_log_volume_)

    # ------------------------------------------------------------------
    # Candidate generation and geometry
    # ------------------------------------------------------------------
    def _split_farthest(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = len(data)
        if n < 2:
            return data, np.empty((0, data.shape[1]), dtype=float)

        data = np.asarray(data, dtype=float)

        dist0 = np.sum((data - data[0]) ** 2, axis=1)
        i = int(np.argmax(dist0))

        disti = np.sum((data - data[i]) ** 2, axis=1)
        j = int(np.argmax(disti))

        if i == j:
            mid = n // 2
            return data[:mid], data[mid:]

        di = np.sum((data - data[i]) ** 2, axis=1)
        dj = np.sum((data - data[j]) ** 2, axis=1)

        mask = di <= dj
        left = data[mask]
        right = data[~mask]

        if len(left) == 0 or len(right) == 0:
            mid = n // 2
            return data[:mid], data[mid:]

        return left, right

    def _n_min(self, X: np.ndarray) -> int:
        X = np.asarray(X, dtype=float)
        _, d = X.shape

        if self.original_n_ is None:
            raise RuntimeError("self.original_n_ is not set. Please call fit() first.")

        if self.min_ball_size is not None:
            return int(max(2, self.min_ball_size))

        n = self.original_n_
        s = math.sqrt(max(n, 2))
        c = d + 2
        n_min = min(s / math.log(math.sqrt(c)), c)
        n_min = int(max(2, math.ceil(n_min)))
        return n_min

    def _sample_residual_candidate_sizes(self, max_m: int) -> List[int]:
        vals = list(range(1, max_m + 1))
        if self.max_residual_candidates is None or max_m <= self.max_residual_candidates:
            return vals
        return self._downsample_int_list(vals, self.max_residual_candidates)

    @staticmethod
    def _sort_by_first_principal_direction(X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        if d == 1:
            direction = np.array([1.0], dtype=float)
        else:
            Xc = X - X.mean(axis=0)
            try:
                _, _, vh = np.linalg.svd(Xc, full_matrices=False)
                direction = vh[0]
            except np.linalg.LinAlgError:
                # Fallback to a deterministic axis when SVD fails numerically.
                direction = np.zeros(d, dtype=float)
                direction[int(np.argmax(np.var(X, axis=0)))] = 1.0
        order = np.argsort(X @ direction)
        return X[order]

    @staticmethod
    def _nearest_center_labels(X: np.ndarray, centers: np.ndarray, chunk_size: int = 20000) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        centers = np.asarray(centers, dtype=float)
        labels = np.empty(X.shape[0], dtype=int)
        c_norm = np.sum(centers * centers, axis=1)

        for start in range(0, X.shape[0], chunk_size):
            stop = min(start + chunk_size, X.shape[0])
            Xb = X[start:stop]
            x_norm = np.sum(Xb * Xb, axis=1)[:, None]
            dist2 = x_norm + c_norm[None, :] - 2.0 * (Xb @ centers.T)
            labels[start:stop] = np.argmin(dist2, axis=1)
        return labels

    # ------------------------------------------------------------------
    # Sufficient statistics and code-length helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _sum_and_sumsq(Y: np.ndarray) -> Tuple[np.ndarray, float]:
        return Y.sum(axis=0), float(np.einsum("ij,ij->", Y, Y))

    @staticmethod
    def _prefix_stats(Xs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        prefix_sum = np.cumsum(Xs, axis=0)
        prefix_sumsq = np.cumsum(np.einsum("ij,ij->i", Xs, Xs))
        return prefix_sum, prefix_sumsq

    @staticmethod
    def _sse_from_stats(n: int, sum_vec: np.ndarray, sumsq: float) -> float:
        if n <= 0:
            return math.inf
        sq = float(sumsq - float(np.dot(sum_vec, sum_vec)) / float(n))
        return max(sq, 0.0)

    @staticmethod
    def _sse_from_stats_vectorized(ns: np.ndarray, sums: np.ndarray, sumsqs: np.ndarray) -> np.ndarray:
        sq = sumsqs - np.sum(sums * sums, axis=1) / ns
        return np.maximum(sq, 0.0)

    @staticmethod
    def _single_ball_length_from_sse(n: int, d: int, sq: float) -> float:
        if n == 0:
            return math.inf
        sigma2 = max(float(sq) / float(d * n), EPS)
        neg_log_like = 0.5 * d * n * (1.0 + LOG_2PI + math.log(sigma2))
        penalty = 0.5 * (d + 1) * math.log(max(n, 2))
        return float(neg_log_like + penalty)

    @staticmethod
    def _single_ball_length_from_sse_array(ns: np.ndarray, d: int, sq: np.ndarray) -> np.ndarray:
        sigma2 = np.maximum(sq / (float(d) * ns), EPS)
        neg_log_like = 0.5 * float(d) * ns * (1.0 + LOG_2PI + np.log(sigma2))
        penalty = 0.5 * float(d + 1) * np.log(np.maximum(ns, 2.0))
        return neg_log_like + penalty

    @staticmethod
    def _compute_background_log_volume(X: np.ndarray) -> float:
        mins = X.min(axis=0) - EPS
        maxs = X.max(axis=0) + EPS
        volume = float(np.prod(np.maximum(maxs - mins, EPS)))
        return float(math.log(volume))

    @staticmethod
    def _entropy(probs: Sequence[float]) -> float:
        out = 0.0
        for p in probs:
            if p > 0:
                out -= p * math.log(p)
        return float(out)

    @staticmethod
    def _ball_volume(radius: float, d: int) -> float:
        radius = max(float(radius), EPS)
        return (d / 2.0) * math.log(math.pi) - math.lgamma(d / 2.0 + 1.0) + d * math.log(radius)

    @staticmethod
    def _downsample_int_list(values: List[int], keep: int) -> List[int]:
        if len(values) <= keep:
            return values
        idx = np.linspace(0, len(values) - 1, keep, dtype=int)
        selected = [values[i] for i in idx]
        if values[0] not in selected:
            selected[0] = values[0]
        if values[-1] not in selected:
            selected[-1] = values[-1]
        return sorted(set(selected))


# ----------------------------------------------------------------------
# Convenience helpers for integration with existing GBC-style code
# ----------------------------------------------------------------------
def generate_granular_balls(X: np.ndarray, **kwargs) -> List[np.ndarray]:
    """Generate and return the final stable granular balls."""
    model = MDLGBG(**kwargs).fit(X)
    return model.get_stable_balls()


def cluster_with_ac(X: np.ndarray, K: Optional[int] = None, **kwargs) -> np.ndarray:
    """
    - When K is None, returns ball index labels from the stable balls.
    - When K is given, first obtains stable balls, then agglomerates ball centers to K clusters.
    """
    from sklearn.cluster import AgglomerativeClustering

    model = MDLGBG(**kwargs).fit(X)
    ball_labels = model.assignments_ if model.assignments_ is not None else model.predict(X)

    if K is None or K >= len(model.stable_balls_):
        return ball_labels

    centers = np.vstack([b.center for b in model.stable_balls_])
    clusterer = AgglomerativeClustering(n_clusters=K, linkage="average")
    center_labels = clusterer.fit_predict(centers)
    return center_labels[ball_labels].astype(int)


def _canonicalize_labels(labels: np.ndarray) -> np.ndarray:
    """Map arbitrary scalar labels to consecutive integer identifiers."""
    values = np.asarray(labels).ravel()
    if values.size == 0:
        raise ValueError("labels must be non-empty")
    _, inverse = np.unique(values, return_inverse=True)
    return inverse.astype(int, copy=False)


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute clustering accuracy through optimal label matching."""
    y_true = _canonicalize_labels(y_true)
    y_pred = _canonicalize_labels(y_pred)

    if y_true.size != y_pred.size:
        raise ValueError("y_true and y_pred must have the same length")

    w = np.zeros((int(y_pred.max()) + 1, int(y_true.max()) + 1), dtype=np.int64)
    np.add.at(w, (y_pred, y_true), 1)
    row_ind, col_ind = linear_sum_assignment(-w)
    return float(w[row_ind, col_ind].sum() / y_true.size)
