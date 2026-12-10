#!/usr/bin/env python3
"""Train and evaluate CBF, Biased SVD, Item-KNN, WRMF, K-Means++, and context re-ranking models."""

import json
import math
import os
import re
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROC_DIR, exist_ok=True)


class SimpleTFIDF:
    def __init__(self, max_features: int = 800, stop_words: set | None = None):
        self.max_features = max_features
        self.stop_words = stop_words or {
            'the', 'and', 'to', 'of', 'a', 'in', 'is', 'for', 'with', 'on', 'at', 'by',
            'an', 'be', 'this', 'that', 'from', 'as', 'are', 'was', 'or', 'it', 'has',
            'have', 'been', 'which', 'its', 'near', 'located', 'also', 'one', 'two',
            'ethiopia', 'ethiopian', 'region', 'tourism', 'zone'
        }
        self.vocabulary_ = {}
        self.idf_ = None

    def _tokenize(self, text: str) -> list[str]:
        return [t for t in re.findall(r'\b[a-zA-Z]{3,}\b', str(text).lower()) if t not in self.stop_words]

    def fit_transform(self, raw_documents: list[str]) -> np.ndarray:
        doc_tokens = []
        df_counts = {}
        for doc in raw_documents:
            toks = self._tokenize(doc)
            doc_tokens.append(toks)
            for t in set(toks):
                df_counts[t] = df_counts.get(t, 0) + 1

        sorted_vocab = sorted(df_counts.items(), key=lambda x: (-x[1], x[0]))[:self.max_features]
        self.vocabulary_ = {w: idx for idx, (w, _) in enumerate(sorted_vocab)}

        N = len(raw_documents)
        self.idf_ = np.zeros(len(self.vocabulary_), dtype=np.float64)
        for w, idx in self.vocabulary_.items():
            self.idf_[idx] = math.log((N + 1.0) / (df_counts.get(w, 1) + 1.0)) + 1.0

        X = np.zeros((N, len(self.vocabulary_)), dtype=np.float64)
        for i, toks in enumerate(doc_tokens):
            if not toks:
                continue
            for t in toks:
                if t in self.vocabulary_:
                    X[i, self.vocabulary_[t]] += 1.0
            X[i] /= len(toks)
            X[i] *= self.idf_
            norm = np.linalg.norm(X[i])
            if norm > 0:
                X[i] /= norm
        return X

    def transform(self, raw_documents: list[str]) -> np.ndarray:
        N = len(raw_documents)
        X = np.zeros((N, len(self.vocabulary_)), dtype=np.float64)
        for i, doc in enumerate(raw_documents):
            toks = self._tokenize(doc)
            if not toks:
                continue
            for t in toks:
                if t in self.vocabulary_:
                    X[i, self.vocabulary_[t]] += 1.0
            X[i] /= len(toks)
            X[i] *= self.idf_
            norm = np.linalg.norm(X[i])
            if norm > 0:
                X[i] /= norm
        return X


class BiasedSVD:
    """Regularized Biased Matrix Factorization (FunkSVD SGD) over observed ratings."""
    def __init__(self, k_factors: int = 12, lr: float = 0.012, reg_bias: float = 0.08,
                 reg_factor: float = 0.12, n_epochs: int = 90, seed: int = 42):
        self.k_factors = k_factors
        self.lr = lr
        self.reg_bias = reg_bias
        self.reg_factor = reg_factor
        self.n_epochs = n_epochs
        self.seed = seed

        self.mu = 0.0
        self.bu = None
        self.bi = None
        self.P = None
        self.Q = None

    def fit(self, u_idx: np.ndarray, i_idx: np.ndarray, ratings: np.ndarray,
            n_users: int, n_items: int) -> 'BiasedSVD':
        rng = np.random.default_rng(self.seed)
        self.mu = float(np.mean(ratings))
        self.bu = np.zeros(n_users, dtype=np.float64)
        self.bi = np.zeros(n_items, dtype=np.float64)
        scale = 0.08 / math.sqrt(max(1, self.k_factors))
        self.P = rng.normal(0.0, scale, size=(n_users, self.k_factors))
        self.Q = rng.normal(0.0, scale, size=(n_items, self.k_factors))

        n_obs = len(ratings)
        order = np.arange(n_obs)

        for epoch in range(self.n_epochs):
            rng.shuffle(order)
            # Mild learning rate decay stabilizes late epochs
            lr_t = self.lr / (1.0 + 0.008 * epoch)
            for idx in order:
                u = u_idx[idx]
                i = i_idx[idx]
                r = ratings[idx]
                pred = self.mu + self.bu[u] + self.bi[i] + float(np.dot(self.P[u], self.Q[i]))
                err = r - pred

                self.bu[u] += lr_t * (err - self.reg_bias * self.bu[u])
                self.bi[i] += lr_t * (err - self.reg_bias * self.bi[i])

                p_u = self.P[u].copy()
                q_i = self.Q[i]
                self.P[u] += lr_t * (err * q_i - self.reg_factor * p_u)
                self.Q[i] += lr_t * (err * p_u - self.reg_factor * q_i)

        return self

    def predict_pair(self, u: int, i: int) -> float:
        raw = self.mu + self.bu[u] + self.bi[i] + float(np.dot(self.P[u], self.Q[i]))
        return float(np.clip(raw, 1.0, 5.0))

    def predict_all_for_user(self, u: int) -> np.ndarray:
        raw = self.mu + self.bu[u] + self.bi + self.Q @ self.P[u]
        return np.clip(raw, 1.0, 5.0)


class ItemKNN:
    """Adjusted Item-Based Collaborative Filtering with significance shrinkage."""
    def __init__(self, k_neighbors: int = 20, shrinkage: float = 5.0):
        self.k_neighbors = k_neighbors
        self.shrinkage = shrinkage
        self.sim = None
        self.R_train = None
        self.mask = None
        self.user_means = None
        self.item_means = None
        self.global_mean = 0.0

    def fit(self, u_idx: np.ndarray, i_idx: np.ndarray, ratings: np.ndarray,
            n_users: int, n_items: int) -> 'ItemKNN':
        self.R_train = np.zeros((n_users, n_items), dtype=np.float64)
        self.mask = np.zeros((n_users, n_items), dtype=bool)
        for u, i, r in zip(u_idx, i_idx, ratings):
            self.R_train[u, i] = r
            self.mask[u, i] = True

        self.global_mean = float(np.mean(ratings))
        self.user_means = np.where(
            self.mask.sum(axis=1) > 0,
            np.divide(self.R_train.sum(axis=1), np.maximum(1, self.mask.sum(axis=1))),
            self.global_mean,
        )
        self.item_means = np.where(
            self.mask.sum(axis=0) > 0,
            np.divide(self.R_train.sum(axis=0), np.maximum(1, self.mask.sum(axis=0))),
            self.global_mean,
        )

        # User-centered ratings on observed items
        centered = np.where(self.mask, self.R_train - self.user_means[:, None], 0.0)
        norms = np.linalg.norm(centered, axis=0)
        denom = np.outer(norms, norms)
        raw_cos = np.divide(centered.T @ centered, np.where(denom > 1e-9, denom, 1.0))
        co_counts = (self.mask.astype(np.float64).T @ self.mask.astype(np.float64))
        self.sim = raw_cos * (co_counts / (co_counts + self.shrinkage))
        np.fill_diagonal(self.sim, 0.0)
        return self

    def predict_pair(self, u: int, i: int) -> float:
        rated_items = np.where(self.mask[u])[0]
        if len(rated_items) == 0:
            return float(self.global_mean)
        sims = self.sim[i, rated_items]
        # Positive-similarity top neighbors
        pos_mask = sims > 0
        if not np.any(pos_mask):
            return float(np.clip(0.6 * self.user_means[u] + 0.4 * self.item_means[i], 1.0, 5.0))
        top_pos = np.argsort(sims[pos_mask])[::-1][:self.k_neighbors]
        nbrs = rated_items[pos_mask][top_pos]
        w = sims[pos_mask][top_pos]
        dev = self.R_train[u, nbrs] - self.user_means[u]
        pred = self.user_means[u] + float(np.sum(w * dev) / max(1e-9, np.sum(np.abs(w))))
        return float(np.clip(pred, 1.0, 5.0))


class ImplicitWRMF:
    """
    Hu-Koren-Volinsky (2008) Weighted Regularized Matrix Factorization (ALS)
    for Top-K next-POI recommendation from real visitor check-ins.
    Confidence c_ui = 1 + alpha * checkin_intensity.
    """
    def __init__(self, k_factors: int = 16, alpha: float = 4.0, reg: float = 12.0,
                 n_iters: int = 15, seed: int = 42):
        self.k_factors = k_factors
        self.alpha = alpha
        self.reg = reg
        self.n_iters = n_iters
        self.seed = seed
        self.X = None
        self.Y = None

    def fit(self, u_idx: np.ndarray, i_idx: np.ndarray, intensity: np.ndarray,
            n_users: int, n_items: int) -> 'ImplicitWRMF':
        rng = np.random.default_rng(self.seed)
        self.X = rng.normal(0.0, 0.1, size=(n_users, self.k_factors))
        self.Y = rng.normal(0.0, 0.1, size=(n_items, self.k_factors))

        P_ui = np.zeros((n_users, n_items), dtype=np.float64)
        C_ui = np.ones((n_users, n_items), dtype=np.float64)
        for u, i, w in zip(u_idx, i_idx, intensity):
            P_ui[u, i] = 1.0
            C_ui[u, i] = 1.0 + self.alpha * float(w)

        I_k = self.reg * np.eye(self.k_factors, dtype=np.float64)

        for _ in range(self.n_iters):
            YtY = self.Y.T @ self.Y + I_k
            for u in range(n_users):
                cu = C_ui[u]
                nz = np.where(P_ui[u] > 0)[0]
                if len(nz) == 0:
                    self.X[u] = 0.0
                    continue
                Y_nz = self.Y[nz]
                c_diff = cu[nz] - 1.0
                A = YtY + (Y_nz.T * c_diff) @ Y_nz
                b = (Y_nz.T * cu[nz]).sum(axis=1)
                self.X[u] = np.linalg.solve(A, b)

            XtX = self.X.T @ self.X + I_k
            for i in range(n_items):
                ci = C_ui[:, i]
                nz = np.where(P_ui[:, i] > 0)[0]
                if len(nz) == 0:
                    self.Y[i] = 0.0
                    continue
                X_nz = self.X[nz]
                c_diff = ci[nz] - 1.0
                A = XtX + (X_nz.T * c_diff) @ X_nz
                b = (X_nz.T * ci[nz]).sum(axis=1)
                self.Y[i] = np.linalg.solve(A, b)

        return self

    def score_all_items(self, u: int) -> np.ndarray:
        return self.Y @ self.X[u]


class SimpleKMeans:
    def __init__(self, k: int = 4, max_iters: int = 100, random_state: int = 42):
        self.k = k
        self.max_iters = max_iters
        self.random_state = random_state
        self.centroids = None
        self.labels = None

    def fit(self, X: np.ndarray) -> 'SimpleKMeans':
        rng = np.random.default_rng(self.random_state)
        n_samples = X.shape[0]
        centroids = [X[rng.integers(0, n_samples)].copy()]
        for _ in range(1, self.k):
            d2 = np.min(np.sum((X[:, None, :] - np.array(centroids)[None, :, :]) ** 2, axis=2), axis=1)
            probs = d2 / max(1e-12, d2.sum())
            next_idx = rng.choice(n_samples, p=probs)
            centroids.append(X[next_idx].copy())
        self.centroids = np.array(centroids, dtype=np.float64)

        for _ in range(self.max_iters):
            dists = np.linalg.norm(X[:, None, :] - self.centroids[None, :, :], axis=2)
            new_labels = np.argmin(dists, axis=1)
            new_centroids = np.zeros_like(self.centroids)
            for j in range(self.k):
                pts = X[new_labels == j]
                new_centroids[j] = pts.mean(axis=0) if len(pts) > 0 else X[rng.integers(0, n_samples)]
            if np.allclose(self.centroids, new_centroids, atol=1e-6):
                self.centroids = new_centroids
                self.labels = new_labels
                break
            self.centroids = new_centroids
            self.labels = new_labels
        return self


def compute_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    n = len(X)
    uniq = np.unique(labels)
    if len(uniq) <= 1 or n <= len(uniq):
        return 0.0
    dists = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    sil_vals = []
    for i in range(n):
        own_c = labels[i]
        own_mask = (labels == own_c)
        if own_mask.sum() <= 1:
            sil_vals.append(0.0)
            continue
        a_i = float(dists[i, own_mask].sum() / (own_mask.sum() - 1))
        b_i = min(
            float(dists[i, labels == c].mean())
            for c in uniq if c != own_c
        )
        sil_vals.append((b_i - a_i) / max(a_i, b_i, 1e-9))
    return float(np.mean(sil_vals))


def assign_persona_name(centroid: np.ndarray, cats: list[str], used_names: set[str]) -> str:
    """Assigns a transparent, non-overlapping persona name driven strictly by centroid values."""
    ranked = sorted(zip(cats, centroid), key=lambda x: -x[1])
    top_cat, top_val = ranked[0]
    sec_cat, sec_val = ranked[1] if len(ranked) > 1 else ('', 0.0)

    if top_val < 0.42:
        cand = "Multi-Interest Explorer"
    elif top_cat == 'Nature & Adventure' and top_val >= 0.72:
        cand = "Dedicated Ecotourism Naturalist"
    elif top_cat == 'Nature & Adventure':
        cand = "Nature & Heritage Hybrid Traveler"
    elif top_cat == 'Historical & Heritage':
        cand = "Cultural Heritage & History Seeker"
    elif top_cat == 'Religious & Spiritual':
        cand = "Sacred Pilgrimage & Monastic Traveler"
    elif top_cat == 'Hospitality & Lodges':
        cand = "Lodge & Retreat Leisure Visitor"
    elif top_cat == 'Culinary & Dining':
        cand = "Culinary & City Culture Traveler"
    elif top_cat == 'Markets & Handicrafts':
        cand = "Artisanal Market & City Explorer"
    else:
        cand = f"{top_cat.split('&')[0].strip()} Specialist"

    if cand in used_names:
        cand = f"{top_cat.split('&')[0].strip()} + {sec_cat.split('&')[0].strip()} Explorer"
    used_names.add(cand)
    return cand


def context_aware_rerank(
    candidates_df: pd.DataFrame,
    base_scores: np.ndarray,
    context: dict,
    regional_sentiment_map: dict,
) -> list[dict]:
    """
    Illustrative rule-based post-filtering multiplier demo:
    - weather == 'rain' (Kiremt rainfall): dampens outdoor trails/markets (x0.40)
      and boosts sheltered museums/cafes/lodges (x1.35).
    - fasting_season == True (Yetsom): dampens flagged nightlife/meat venues (x0.50)
      and promotes spiritual/dining venues (x1.25).
    - carrying_capacity_throttle == True: optional dampening (x0.55) on flagship
      Lalibela monuments to illustrate destination policy controls.
    """
    rows = []
    for idx, (_, poi) in enumerate(candidates_df.iterrows()):
        base = float(base_scores[idx])
        mult = 1.0
        reasons = []

        cat = str(poi['category'])
        is_outdoor = bool(poi['is_outdoor'])
        fasting_conflict = bool(poi['fasting_conflict'])
        is_lalibela = bool(poi['is_lalibela_heritage'])
        dest = str(poi['destination'])

        if context.get('weather') == 'rain':
            if is_outdoor:
                mult *= 0.40
                reasons.append('Kiremt Outdoor Penalty (x0.40)')
            elif cat in ('Historical & Heritage', 'Culinary & Dining', 'Hospitality & Lodges'):
                mult *= 1.35
                reasons.append('Rain-Sheltered Indoor Boost (x1.35)')

        if context.get('fasting_season'):
            if fasting_conflict:
                mult *= 0.50
                reasons.append('Yetsom Meat/Nightlife Penalty (x0.50)')
            elif cat in ('Religious & Spiritual', 'Culinary & Dining'):
                mult *= 1.25
                reasons.append('Yetsom Fasting-Friendly Boost (x1.25)')

        if context.get('carrying_capacity_throttle') and is_lalibela:
            mult *= 0.55
            reasons.append('Lalibela Congestion Dampening (x0.55)')

        dest_sent = float(regional_sentiment_map.get(dest, 0.80))
        sent_factor = 0.95 + 0.10 * dest_sent
        final = base * mult * sent_factor

        rows.append({
            'attraction_id': poi['attraction_id'],
            'name': poi['name'],
            'destination': dest,
            'category': cat,
            'is_outdoor': is_outdoor,
            'is_lalibela_heritage': is_lalibela,
            'base_score': round(base, 4),
            'context_multiplier': round(mult * sent_factor, 4),
            'final_score': round(final, 4),
            'rationale': '; '.join(reasons) if reasons else 'Baseline Relevance',
        })

    rows.sort(key=lambda r: -r['final_score'])
    return rows


def split_per_user(df: pd.DataFrame, test_ratio: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    train_parts, test_parts = [], []
    for _, grp in df.groupby('user_id', sort=True):
        idx = grp.index.to_numpy().copy()
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_ratio)))
        if len(idx) - n_test < 2:
            n_test = 1
        test_parts.append(df.loc[idx[:n_test]])
        train_parts.append(df.loc[idx[n_test:]])
    return (
        pd.concat(train_parts).reset_index(drop=True),
        pd.concat(test_parts).reset_index(drop=True),
    )


def split_chronological(df: pd.DataFrame, test_ratio: float = 0.2):
    """Per-user time-ordered holdout where earlier visits predict final visits."""
    sort_col = 'visit_sequence' if 'visit_sequence' in df.columns else 'first_visit'
    ordered = df.sort_values(['user_id', sort_col, 'attraction_id'])
    train_parts, test_parts = [], []
    for _, grp in ordered.groupby('user_id', sort=True):
        n_test = max(1, int(round(len(grp) * test_ratio)))
        if len(grp) - n_test < 2:
            n_test = 1
        train_parts.append(grp.iloc[:-n_test])
        test_parts.append(grp.iloc[-n_test:])
    return (
        pd.concat(train_parts).reset_index(drop=True),
        pd.concat(test_parts).reset_index(drop=True),
    )


def apply_k_core(df: pd.DataFrame, min_user_pois: int = 4, min_poi_users: int = 2) -> pd.DataFrame:
    core = df.copy()
    while True:
        u_cnt = core['user_id'].value_counts()
        i_cnt = core['attraction_id'].value_counts()
        next_core = core[
            core['user_id'].isin(u_cnt[u_cnt >= min_user_pois].index) &
            core['attraction_id'].isin(i_cnt[i_cnt >= min_poi_users].index)
        ].copy()
        if len(next_core) == len(core):
            return next_core.reset_index(drop=True)
        core = next_core


def haversine_item_matrix(pois_df: pd.DataFrame, item_ids: list[str]) -> np.ndarray:
    g = pois_df.set_index('attraction_id').loc[item_ids]
    lat = np.radians(g['latitude'].to_numpy(dtype=np.float64))
    lon = np.radians(g['longitude'].to_numpy(dtype=np.float64))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * (np.sin(dlon / 2.0) ** 2)
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def minmax(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo < 1e-12:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def build_user_stats_and_cbf(
    train_df: pd.DataFrame,
    item_tfidf: np.ndarray,
    n_users: int,
    n_items: int,
):
    u_arr = train_df['u_idx'].to_numpy(dtype=np.int32)
    i_arr = train_df['i_idx'].to_numpy(dtype=np.int32)
    r_arr = train_df['rating'].to_numpy(dtype=np.float64)

    global_mean = float(np.mean(r_arr))
    user_sums = np.zeros(n_users, dtype=np.float64)
    user_cnts = np.zeros(n_users, dtype=np.float64)
    item_sums = np.zeros(n_items, dtype=np.float64)
    item_cnts = np.zeros(n_items, dtype=np.float64)
    train_seen = [set() for _ in range(n_users)]
    profiles = np.zeros((n_users, item_tfidf.shape[1]), dtype=np.float64)

    for u, i, r in zip(u_arr, i_arr, r_arr):
        user_sums[u] += r
        user_cnts[u] += 1.0
        item_sums[i] += r
        item_cnts[i] += 1.0
        train_seen[u].add(int(i))
        profiles[u] += r * item_tfidf[i]

    user_means = np.where(user_cnts > 0, user_sums / np.maximum(1.0, user_cnts), global_mean)
    item_means = np.where(item_cnts > 0, item_sums / np.maximum(1.0, item_cnts), global_mean)
    norms = np.linalg.norm(profiles, axis=1, keepdims=True)
    profiles = np.divide(profiles, np.where(norms > 1e-9, norms, 1.0))
    cbf_sim = profiles @ item_tfidf.T
    return {
        'global_mean': global_mean,
        'user_means': user_means,
        'item_means': item_means,
        'item_cnts': item_cnts,
        'train_seen': train_seen,
        'cbf_sim': cbf_sim,
    }


def evaluate_topk(rankers: dict, train_seen: list[set[int]], test_df: pd.DataFrame, n_items: int, k: int = 10) -> dict:
    test_gt = {}
    for u, i in zip(test_df['u_idx'], test_df['i_idx']):
        test_gt.setdefault(int(u), set()).add(int(i))

    ranking_metrics = {}
    for r_name, score_fn in rankers.items():
        hits, precs, recs, ndcgs, mrrs = [], [], [], [], []
        rec_items_union = set()
        for u, gt_set in test_gt.items():
            scores = np.array(score_fn(u), dtype=np.float64)
            for seen_i in train_seen[u]:
                scores[seen_i] = -1e9
            topk = np.argsort(-scores, kind='mergesort')[:k]
            rec_items_union.update(topk.tolist())
            rels = [1 if int(idx) in gt_set else 0 for idx in topk]
            n_hit = sum(rels)
            hits.append(1.0 if n_hit > 0 else 0.0)
            precs.append(n_hit / k)
            recs.append(n_hit / len(gt_set))
            dcg = sum(rel / math.log2(rank + 2) for rank, rel in enumerate(rels))
            idcg = sum(1.0 / math.log2(rank + 2) for rank in range(min(k, len(gt_set))))
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
            mrrs.append(next((1.0 / (rank + 1) for rank, rel in enumerate(rels) if rel == 1), 0.0))

        ranking_metrics[r_name] = {
            f'HR@{k}': round(float(np.mean(hits)), 4),
            f'Precision@{k}': round(float(np.mean(precs)), 4),
            f'Recall@{k}': round(float(np.mean(recs)), 4),
            f'NDCG@{k}': round(float(np.mean(ndcgs)), 4),
            'MRR': round(float(np.mean(mrrs)), 4),
            'Coverage_Pct': round(100.0 * len(rec_items_union) / n_items, 2),
        }
    return ranking_metrics


def make_ranker_dict(
    n_items: int,
    stats: dict,
    D: np.ndarray,
    svd_model: BiasedSVD,
    wrmf_model: ImplicitWRMF,
    hybrid_weights: tuple[float, float, float],
    seed_random: int = 42,
) -> dict:
    rng_rand = np.random.default_rng(seed_random)
    rand_scores_base = rng_rand.random(n_items)
    pop_counts = stats['item_cnts']
    seen = stats['train_seen']
    cbf = stats['cbf_sim']
    aw, ac, asvd = hybrid_weights

    def nearest_score(u: int) -> np.ndarray:
        s_idx = list(seen[u])
        return -D[:, s_idx].min(axis=1)

    def near_pop_score(u: int) -> np.ndarray:
        s_idx = list(seen[u])
        return np.exp(-D[:, s_idx] / 10.0).sum(axis=1) * np.log1p(pop_counts)

    return {
        'User Mean / Random': lambda u: rand_scores_base.copy(),
        'Popularity Baseline': lambda u: pop_counts.copy(),
        'Nearest-POI (Geo)': nearest_score,
        'Near + Pop (Geo)': near_pop_score,
        'Content-Based (TF-IDF)': lambda u: cbf[u].copy(),
        'Biased SVD (SGD)': lambda u: svd_model.predict_all_for_user(u),
        'WRMF (Implicit ALS)': lambda u: wrmf_model.score_all_items(u),
        'Hybrid (WRMF + CBF + SVD)': lambda u: (
            aw * minmax(wrmf_model.score_all_items(u)) +
            ac * minmax(cbf[u]) +
            asvd * minmax(svd_model.predict_all_for_user(u))
        ),
    }


def evaluate_dataset_split(
    df: pd.DataFrame,
    pois_df: pd.DataFrame,
    full_tfidf: np.ndarray,
    poi_to_full_row: dict,
    svd_cfg: tuple[int, float],
    hybrid_w_cbf: float,
    rank_weights: tuple[float, float, float],
    split_mode: str = 'random',
    seed: int = 42,
    eval_rating: bool = False,
) -> dict:
    work = df.copy()
    users = sorted(work['user_id'].unique())
    items = sorted(work['attraction_id'].unique())
    u_map = {u: idx for idx, u in enumerate(users)}
    i_map = {it: idx for idx, it in enumerate(items)}
    n_users, n_items = len(users), len(items)
    work['u_idx'] = work['user_id'].map(u_map)
    work['i_idx'] = work['attraction_id'].map(i_map)

    item_tfidf = np.array([full_tfidf[poi_to_full_row[pid]] for pid in items])
    D = haversine_item_matrix(pois_df, items)

    if split_mode == 'time':
        train_df, test_df = split_chronological(work, test_ratio=0.2)
    else:
        train_df, test_df = split_per_user(work, test_ratio=0.2, seed=seed)

    stats = build_user_stats_and_cbf(train_df, item_tfidf, n_users, n_items)
    u_tr = train_df['u_idx'].to_numpy(dtype=np.int32)
    i_tr = train_df['i_idx'].to_numpy(dtype=np.int32)
    r_tr = train_df['rating'].to_numpy(dtype=np.float64)

    k_fac, reg_f = svd_cfg
    svd_model = BiasedSVD(k_factors=k_fac, lr=0.014, reg_bias=0.08, reg_factor=reg_f, n_epochs=95, seed=42)
    svd_model.fit(u_tr, i_tr, r_tr, n_users, n_items)

    wrmf_model = ImplicitWRMF(k_factors=16, alpha=3.5, reg=10.0, n_iters=15, seed=42)
    wrmf_model.fit(u_tr, i_tr, np.log1p(train_df['checkin_count'].to_numpy(dtype=np.float64)), n_users, n_items)

    rating_metrics = None
    if eval_rating:
        u_te = test_df['u_idx'].to_numpy(dtype=np.int32)
        i_te = test_df['i_idx'].to_numpy(dtype=np.int32)
        r_te = test_df['rating'].to_numpy(dtype=np.float64)

        knn_model = ItemKNN(k_neighbors=20, shrinkage=4.0).fit(u_tr, i_tr, r_tr, n_users, n_items)

        def eval_err(preds: np.ndarray) -> dict:
            err = r_te - preds
            return {
                'RMSE': round(float(np.sqrt(np.mean(err ** 2))), 4),
                'MAE': round(float(np.mean(np.abs(err))), 4),
            }

        pred_svd = np.array([svd_model.predict_pair(u, i) for u, i in zip(u_te, i_te)])
        cbf_sim = stats['cbf_sim']
        u_means = stats['user_means']
        pred_cbf_est = np.array([
            np.clip(u_means[u] + 0.8 * (cbf_sim[u, i] - float(np.mean(cbf_sim[u]))), 1.0, 5.0)
            for u, i in zip(u_te, i_te)
        ])
        pred_hybrid = np.clip((1.0 - hybrid_w_cbf) * pred_svd + hybrid_w_cbf * pred_cbf_est, 1.0, 5.0)

        rating_metrics = {
            'Global Mean': eval_err(np.full(len(r_te), stats['global_mean'])),
            'Item Mean': eval_err(np.array([stats['item_means'][i] for i in i_te])),
            'User Mean': eval_err(np.array([u_means[u] for u in u_te])),
            'Item-KNN (Cosine)': eval_err(np.array([knn_model.predict_pair(u, i) for u, i in zip(u_te, i_te)])),
            'Biased SVD (SGD)': eval_err(pred_svd),
            'Hybrid (SVD + CBF)': eval_err(pred_hybrid),
        }

    rankers = make_ranker_dict(n_items, stats, D, svd_model, wrmf_model, rank_weights, seed_random=seed)
    ranking_metrics = evaluate_topk(rankers, stats['train_seen'], test_df, n_items, k=10)
    return {
        'n_users': n_users,
        'n_items': n_items,
        'n_interactions': int(len(work)),
        'n_train': int(len(train_df)),
        'n_test': int(len(test_df)),
        'rating_prediction': rating_metrics,
        'topk_ranking': ranking_metrics,
        'svd_model': svd_model,
        'wrmf_model': wrmf_model,
        'stats': stats,
        'items': items,
        'users': users,
    }


def main():
    print("=== Step 05: Adaptive Recommender Modeling & Robustness Evaluation ===")
    pois_df = pd.read_csv(os.path.join(PROC_DIR, "attractions_enriched.csv"))
    inter_df = pd.read_csv(os.path.join(PROC_DIR, "user_item_interactions.csv"))
    all_inter_df = pd.read_csv(os.path.join(PROC_DIR, "user_item_interactions_all.csv"))
    regional_df = pd.read_csv(os.path.join(PROC_DIR, "regional_sentiment_summary.csv"))
    reg_sent_map = regional_df.set_index('destination')['mean_vader_compound'].to_dict()

    tfidf = SimpleTFIDF(max_features=800)
    full_tfidf = tfidf.fit_transform(pois_df['rich_text'].fillna('').tolist())
    poi_to_full_row = {pid: idx for idx, pid in enumerate(pois_df['attraction_id'])}

    # Train-only inner validation split to select SVD hyperparameters and hybrid blend weights cleanly
    core_users = sorted(inter_df['user_id'].unique())
    core_items = sorted(inter_df['attraction_id'].unique())
    u_map = {u: idx for idx, u in enumerate(core_users)}
    i_map = {it: idx for idx, it in enumerate(core_items)}
    n_users, n_items = len(core_users), len(core_items)
    core_work = inter_df.copy()
    core_work['u_idx'] = core_work['user_id'].map(u_map)
    core_work['i_idx'] = core_work['attraction_id'].map(i_map)
    core_item_tfidf = np.array([full_tfidf[poi_to_full_row[pid]] for pid in core_items])
    core_D = haversine_item_matrix(pois_df, core_items)

    primary_train_df, primary_test_df = split_per_user(core_work, test_ratio=0.2, seed=42)
    sub_tr_df, val_df = split_per_user(primary_train_df, test_ratio=0.18, seed=101)
    sub_stats = build_user_stats_and_cbf(sub_tr_df, core_item_tfidf, n_users, n_items)

    sub_u = sub_tr_df['u_idx'].to_numpy(dtype=np.int32)
    sub_i = sub_tr_df['i_idx'].to_numpy(dtype=np.int32)
    sub_r = sub_tr_df['rating'].to_numpy(dtype=np.float64)
    val_u = val_df['u_idx'].to_numpy(dtype=np.int32)
    val_i = val_df['i_idx'].to_numpy(dtype=np.int32)
    val_r = val_df['rating'].to_numpy(dtype=np.float64)

    best_cfg, best_val_rmse, best_cand = None, 999.0, None
    for k_fac in (8, 12, 16):
        for reg_f in (0.08, 0.14):
            cand = BiasedSVD(k_factors=k_fac, lr=0.014, reg_bias=0.08, reg_factor=reg_f, n_epochs=80, seed=42)
            cand.fit(sub_u, sub_i, sub_r, n_users, n_items)
            preds_val = np.array([cand.predict_pair(u, i) for u, i in zip(val_u, val_i)])
            rmse_val = float(np.sqrt(np.mean((val_r - preds_val) ** 2)))
            if rmse_val < best_val_rmse:
                best_val_rmse = rmse_val
                best_cfg = (k_fac, reg_f)
                best_cand = cand

    # Select explicit SVD+CBF weight strictly on inner validation fold using sub_tr CBF/means (zero leakage)
    best_svd_val_preds = np.array([best_cand.predict_pair(u, i) for u, i in zip(val_u, val_i)])
    sub_cbf = sub_stats['cbf_sim']
    sub_umeans = sub_stats['user_means']
    val_cbf_est = np.array([
        np.clip(sub_umeans[u] + 0.8 * (sub_cbf[u, i] - float(np.mean(sub_cbf[u]))), 1.0, 5.0)
        for u, i in zip(val_u, val_i)
    ])
    best_w_cbf, best_hyb_val = 0.0, 999.0
    for w_c in (0.0, 0.08, 0.15, 0.25):
        blended_v = (1.0 - w_c) * best_svd_val_preds + w_c * val_cbf_est
        rm_v = float(np.sqrt(np.mean((val_r - blended_v) ** 2)))
        if rm_v < best_hyb_val:
            best_hyb_val = rm_v
            best_w_cbf = w_c

    # Select Top-10 hybrid rank weights strictly on inner validation fold
    sub_wrmf = ImplicitWRMF(k_factors=16, alpha=3.5, reg=10.0, n_iters=15, seed=42)
    sub_wrmf.fit(sub_u, sub_i, np.log1p(sub_tr_df['checkin_count'].to_numpy(dtype=np.float64)), n_users, n_items)
    val_candidates = [(0.8, 0.1, 0.1), (0.7, 0.2, 0.1), (0.6, 0.25, 0.15), (0.5, 0.3, 0.2)]
    best_rank_weights = val_candidates[0]
    best_val_hr = -1.0
    for cand_w in val_candidates:
        r_cand = make_ranker_dict(n_items, sub_stats, core_D, best_cand, sub_wrmf, cand_w)
        val_res = evaluate_topk({'h': r_cand['Hybrid (WRMF + CBF + SVD)']}, sub_stats['train_seen'], val_df, n_items, k=10)
        if val_res['h']['HR@10'] > best_val_hr:
            best_val_hr = val_res['h']['HR@10']
            best_rank_weights = cand_w

    print(f"1. Train-Only Validation: BiasedSVD(k={best_cfg[0]}, reg={best_cfg[1]}, val_RMSE={best_val_rmse:.4f}), "
          f"w_CBF={best_w_cbf}, rank_weights={best_rank_weights} (val_HR@10={best_val_hr:.4f})")

    # Primary held-out split (seed=42) for rating prediction and point comparison
    primary_res = evaluate_dataset_split(
        inter_df, pois_df, full_tfidf, poi_to_full_row,
        best_cfg, best_w_cbf, best_rank_weights, split_mode='random', seed=42, eval_rating=True
    )
    print(f"2. Primary Held-Out Split (seed=42, {n_users} visitors x {n_items} POIs | Train={primary_res['n_train']}, Test={primary_res['n_test']}):")
    for name, vals in primary_res['rating_prediction'].items():
        print(f"   [Explicit] {name:20s} -> RMSE={vals['RMSE']:.4f}, MAE={vals['MAE']:.4f}")
    for name, vals in primary_res['topk_ranking'].items():
        print(f"   [Top-10  ] {name:26s} -> HR@10={vals['HR@10']:.4f}, NDCG@10={vals['NDCG@10']:.4f}, MRR={vals['MRR']:.4f}, Cov={vals['Coverage_Pct']:.1f}%")

    # 10-seed random split robustness across all rating and Top-10 ranking models
    seed_runs = []
    seed_rating_runs = []
    for s in range(10):
        res_s = evaluate_dataset_split(
            inter_df, pois_df, full_tfidf, poi_to_full_row,
            best_cfg, best_w_cbf, best_rank_weights, split_mode='random', seed=s, eval_rating=True
        )
        seed_runs.append(res_s['topk_ranking'])
        seed_rating_runs.append(res_s['rating_prediction'])

    rating_names = list(primary_res['rating_prediction'].keys())
    multiseed_rating_summary = {}
    for rn in rating_names:
        rmses = [sr[rn]['RMSE'] for sr in seed_rating_runs]
        maes = [sr[rn]['MAE'] for sr in seed_rating_runs]
        multiseed_rating_summary[rn] = {
            'RMSE_mean': round(float(np.mean(rmses)), 4),
            'RMSE_sd': round(float(np.std(rmses, ddof=1)), 4),
            'MAE_mean': round(float(np.mean(maes)), 4),
            'MAE_sd': round(float(np.std(maes, ddof=1)), 4),
        }

    ranker_names = list(primary_res['topk_ranking'].keys())
    multiseed_summary = {}
    for rn in ranker_names:
        hrs = [sr[rn]['HR@10'] for sr in seed_runs]
        ndcgs = [sr[rn]['NDCG@10'] for sr in seed_runs]
        mrrs = [sr[rn]['MRR'] for sr in seed_runs]
        covs = [sr[rn]['Coverage_Pct'] for sr in seed_runs]
        multiseed_summary[rn] = {
            'HR@10_mean': round(float(np.mean(hrs)), 4),
            'HR@10_sd': round(float(np.std(hrs, ddof=1)), 4),
            'NDCG@10_mean': round(float(np.mean(ndcgs)), 4),
            'NDCG@10_sd': round(float(np.std(ndcgs, ddof=1)), 4),
            'MRR_mean': round(float(np.mean(mrrs)), 4),
            'Coverage_Pct_mean': round(float(np.mean(covs)), 2),
        }

    hyb_diffs = [round(sr['Hybrid (WRMF + CBF + SVD)']['HR@10'] - sr['WRMF (Implicit ALS)']['HR@10'], 4) for sr in seed_runs]
    wrmf_vs_geo = [round(sr['WRMF (Implicit ALS)']['HR@10'] - sr['Nearest-POI (Geo)']['HR@10'], 4) for sr in seed_runs]
    print("\n3. 10-Seed Random Split Mean +- SD (seeds 0..9):")
    for rn, ms in multiseed_rating_summary.items():
        print(f"   [Explicit] {rn:20s} -> RMSE={ms['RMSE_mean']:.4f} +- {ms['RMSE_sd']:.4f}, MAE={ms['MAE_mean']:.4f} +- {ms['MAE_sd']:.4f}")
    for rn, ms in multiseed_summary.items():
        print(f"   [Top-10  ] {rn:26s} -> HR@10={100*ms['HR@10_mean']:.1f}% +- {100*ms['HR@10_sd']:.1f}%, NDCG@10={ms['NDCG@10_mean']:.4f}, Cov={ms['Coverage_Pct_mean']:.1f}%")
    print(f"   Hybrid vs WRMF diffs (HR@10): {[round(100*x, 1) for x in hyb_diffs]} | Wins/Losses/Ties = {sum(x>0 for x in hyb_diffs)}/{sum(x<0 for x in hyb_diffs)}/{sum(x==0 for x in hyb_diffs)}")
    print(f"   WRMF vs Nearest-POI diffs:    {[round(100*x, 1) for x in wrmf_vs_geo]} | Wins/Losses/Ties = {sum(x>0 for x in wrmf_vs_geo)}/{sum(x<0 for x in wrmf_vs_geo)}/{sum(x==0 for x in wrmf_vs_geo)}")

    # Chronological (time-ordered) evaluation: earlier visits predict later visits
    temporal_res = evaluate_dataset_split(
        inter_df, pois_df, full_tfidf, poi_to_full_row,
        best_cfg, best_w_cbf, best_rank_weights, split_mode='time', seed=42, eval_rating=False
    )
    print("\n4. Time-Ordered Holdout (Earlier Visits Predict Later Ones):")
    for rn, vals in temporal_res['topk_ranking'].items():
        print(f"   {rn:26s} -> HR@10={100*vals['HR@10']:.1f}%, NDCG@10={vals['NDCG@10']:.4f}")

    # Spatial radius sensitivity check across 10 random seeds (<=15 km, <=3 km, <=1 km)
    radius_sensitivity = {}
    for km in (15.0, 3.0, 1.0):
        sub_df = apply_k_core(all_inter_df[all_inter_df['mean_dist_km'] <= km], min_user_pois=4, min_poi_users=2)
        if km == 15.0:
            km_runs = seed_runs
            km_u, km_p, km_i = n_users, n_items, int(len(inter_df))
        else:
            km_runs = []
            for s in range(10):
                rs = evaluate_dataset_split(
                    sub_df, pois_df, full_tfidf, poi_to_full_row,
                    best_cfg, best_w_cbf, best_rank_weights, split_mode='random', seed=s, eval_rating=False
                )
                km_runs.append(rs['topk_ranking'])
                km_u, km_p, km_i = rs['n_users'], rs['n_items'], rs['n_interactions']

        hr_means = {rn: round(100.0 * float(np.mean([r[rn]['HR@10'] for r in km_runs])), 1) for rn in ranker_names}
        hr_sds = {rn: round(100.0 * float(np.std([r[rn]['HR@10'] for r in km_runs], ddof=1)), 1) for rn in ranker_names}
        radius_sensitivity[f"<={int(km)}km"] = {
            'max_dist_km': km,
            'users': km_u,
            'pois': km_p,
            'interactions': km_i,
            'HR@10_mean_pct': hr_means,
            'HR@10_sd_pct': hr_sds,
        }
        print(f"\n5. Radius Sensitivity 10-Seed Mean (<={int(km)}km: {km_u} users x {km_p} POIs, {km_i} pairs): "
              f"Pop={hr_means['Popularity Baseline']}%, Nearest={hr_means['Nearest-POI (Geo)']}%, "
              f"WRMF={hr_means['WRMF (Implicit ALS)']}%, Hybrid={hr_means['Hybrid (WRMF + CBF + SVD)']}%")

    # K-Means++ persona clustering on visitors with >=3 matched POIs
    u_all_counts = all_inter_df['user_id'].value_counts()
    persona_users = u_all_counts[u_all_counts >= 3].index
    p_df = all_inter_df[all_inter_df['user_id'].isin(persona_users)].copy()
    cats = sorted(pois_df['category'].unique())
    user_cat_pivot = p_df.pivot_table(index='user_id', columns='category', values='rating', aggfunc='mean').reindex(columns=cats).fillna(0.0)
    X_raw = user_cat_pivot.to_numpy(dtype=np.float64)
    row_norms = np.linalg.norm(X_raw, axis=1, keepdims=True)
    X_norm = np.divide(X_raw, np.where(row_norms > 1e-9, row_norms, 1.0))

    kmeans = SimpleKMeans(k=4, max_iters=100, random_state=42).fit(X_norm)
    sil_score = compute_silhouette(X_norm, kmeans.labels)

    used_pnames = set()
    persona_clusters = []
    for cid in range(kmeans.k):
        centroid = kmeans.centroids[cid]
        cnt = int(np.sum(kmeans.labels == cid))
        label = assign_persona_name(centroid, cats, used_pnames)
        profile = {c: round(float(centroid[j]), 4) for j, c in enumerate(cats)}
        persona_clusters.append({
            'cluster_id': cid,
            'persona_label': label,
            'visitor_count': cnt,
            'visitor_share_pct': round(100.0 * cnt / len(user_cat_pivot), 1),
            'centroid': profile,
        })

    persona_summary = {
        'n_visitors_clustered': int(len(user_cat_pivot)),
        'min_pois_per_visitor': 3,
        'k': kmeans.k,
        'silhouette_score': round(sil_score, 4),
        'categories': cats,
        'clusters': sorted(persona_clusters, key=lambda c: -c['visitor_count']),
    }
    print(f"\n6. K-Means++ Tourist Personas ({persona_summary['n_visitors_clustered']} repeat visitors, Silhouette={sil_score:.4f}):")
    for cl in persona_summary['clusters']:
        top2 = sorted(cl['centroid'].items(), key=lambda x: -x[1])[:2]
        print(f"   Cluster {cl['cluster_id']} [{cl['persona_label']}] (n={cl['visitor_count']}, {cl['visitor_share_pct']}%): {top2[0][0]}={top2[0][1]:.3f}, {top2[1][0]}={top2[1][1]:.3f}")

    # Illustrative rule-based contextual adaptation demo seeded from mean trained Hybrid Ranker scores
    aw, ac, asvd = best_rank_weights
    all_hybrid = np.zeros(n_items, dtype=np.float64)
    for u_idx_i in range(n_users):
        w_u = minmax(primary_res['wrmf_model'].score_all_items(u_idx_i))
        s_u = minmax(primary_res['svd_model'].predict_all_for_user(u_idx_i))
        c_u = minmax(primary_res['stats']['cbf_sim'][u_idx_i])
        all_hybrid += (aw * w_u + ac * c_u + asvd * s_u)
    all_hybrid /= max(1, n_users)
    core_score_map = {pid: float(all_hybrid[idx]) for idx, pid in enumerate(primary_res['items'])}

    addis_core_cands = pois_df[pois_df['attraction_id'].isin(core_score_map) & (pois_df['destination'] == 'Addis Ababa')].copy()
    addis_base = np.array([core_score_map[pid] for pid in addis_core_cands['attraction_id']], dtype=np.float64)

    rerank_clear = context_aware_rerank(
        addis_core_cands, addis_base,
        context={'weather': 'clear', 'fasting_season': False, 'carrying_capacity_throttle': False},
        regional_sentiment_map=reg_sent_map
    )
    rerank_rain_fast = context_aware_rerank(
        addis_core_cands, addis_base,
        context={'weather': 'rain', 'fasting_season': True, 'carrying_capacity_throttle': False},
        regional_sentiment_map=reg_sent_map
    )

    cars_results = {
        'simulation_note': 'Illustrative rule-based contextual multiplier demo applied to aggregate trained Hybrid Ranker scores on core Addis Ababa POIs; not a held-out predictive evaluation.',
        'addis_clear_top25': rerank_clear,
        'addis_kiremt_rain_yetsom_top25': rerank_rain_fast,
    }

    eval_payload = {
        'dataset_summary': {
            'total_pois': int(len(pois_df)),
            'core_users': n_users,
            'core_pois': n_items,
            'core_interactions': int(len(inter_df)),
            'train_interactions': int(primary_res['n_train']),
            'test_interactions': int(primary_res['n_test']),
            'selected_svd_k': best_cfg[0],
            'selected_svd_reg': best_cfg[1],
            'hybrid_cbf_weight': best_w_cbf,
            'selected_rank_weights_wrmf_cbf_svd': list(best_rank_weights),
        },
        'rating_prediction': primary_res['rating_prediction'],
        'rating_multiseed_10_splits': multiseed_rating_summary,
        'topk_ranking': primary_res['topk_ranking'],
        'multiseed_10_splits': {
            'summary': multiseed_summary,
            'hybrid_minus_wrmf_hr10': hyb_diffs,
            'wrmf_minus_nearest_hr10': wrmf_vs_geo,
            'hybrid_vs_wrmf_wins_losses_ties': [
                sum(x > 0 for x in hyb_diffs),
                sum(x < 0 for x in hyb_diffs),
                sum(x == 0 for x in hyb_diffs),
            ],
        },
        'temporal_split': {
            'train_interactions': temporal_res['n_train'],
            'test_interactions': temporal_res['n_test'],
            'topk_ranking': temporal_res['topk_ranking'],
        },
        'radius_sensitivity': radius_sensitivity,
    }
    with open(os.path.join(PROC_DIR, "model_evaluation_metrics.json"), 'w') as f:
        json.dump(eval_payload, f, indent=2)
    with open(os.path.join(PROC_DIR, "persona_summary.json"), 'w') as f:
        json.dump(persona_summary, f, indent=2)
    with open(os.path.join(PROC_DIR, "context_reranking_results.json"), 'w') as f:
        json.dump(cars_results, f, indent=2)

    print("\nSaved model_evaluation_metrics.json, persona_summary.json, context_reranking_results.json successfully.")


if __name__ == '__main__':
    main()
