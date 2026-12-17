"""Gap-innovation synthesis S1 fallback (docs/neural_hmsc_gap_innovation_synthesis_2026-12-07.md,
section 4, step 7): the one pre-registered condition under which a neural
component is justified at all in this line of inquiry.

Linear TICA on the real production-chain trajectories (examples/run_slow_mode_tica_diagnostic.py,
run on LUMI as job 24567267) came back with weak R^2(omega_top1 ~ top-3 TICs):
0.300 (classical arm) and 0.206 (production arm), both at or below the 0.3
threshold the synthesis set as the trigger for this stage. Per the spec:

    "R^2(s ~ top-3 TICs) < 0.3 (no linear slow mode explains Omega): this is
    the one outcome that justifies the neural stage. Fit a VAMPnet on the
    same trajectories: 2-layer MLP, 32 units, VAMP-2 score at tau = 20,
    trained on 2 seeds, validated on the held-out seed. Advance only if the
    held-out VAMP-2 score beats linear TICA's by a margin larger than its
    seed-to-seed spread."

This script implements exactly that, nothing more: no amortization across
datasets, no proposal density, no deployment. It is purely a slow-mode
*discovery* check, reusing the already-persisted raw trajectories
(--raw-dir output from the main diagnostic) -- it needs neither hmsc-hpc nor
TensorFlow, only numpy/scipy/pytorch, so it runs entirely locally.

Decision rule per arm, over 3 leave-one-seed-out splits (train on 2 seeds,
evaluate held-out VAMP-2 score on the third, never trained on):
    margin = mean(VAMPnet held-out score) - mean(TICA held-out score)
    spread = std(TICA held-out scores across the 3 splits)
    advance (build something on the VAMPnet coordinate) iff margin > spread
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "examples"))

from run_slow_mode_tica_diagnostic import (  # noqa: E402
    SEEDS_SAMPLE,
    integrated_autocorr_time,
    solve_tica,
)

LAG = 20  # pre-registered: "VAMP-2 score at tau = 20"
K = 2  # matches the near-degenerate top-2 subspace the linear analysis found
ARMS = ("classical", "production")


def load_raw(raw_dir: Path, seeds):
    per_seed = {}
    for seed in seeds:
        per_arm = {}
        for tag in ARMS:
            npz_path = raw_dir / f"{seed}_{tag}.npz"
            per_arm[tag] = dict(np.load(npz_path, allow_pickle=True))
        per_seed[seed] = per_arm
    return per_seed


def build_standardized_features(per_seed, seeds):
    """Mirrors run_slow_mode_tica_diagnostic.main's feature construction
    exactly: base features + the 3 Omega entries slowest in the classical
    arm (by mean integrated autocorrelation time), pooled-standardized per
    arm across all 3 seeds."""
    feature_names = list(per_seed[seeds[0]]["classical"]["feature_names"])
    pair_i = per_seed[seeds[0]]["classical"]["pair_i"]
    n_pairs = len(pair_i)

    tau_int_omega_classical = np.zeros((len(seeds), n_pairs))
    for si, seed in enumerate(seeds):
        for p in range(n_pairs):
            tau_int_omega_classical[si, p] = integrated_autocorr_time(
                per_seed[seed]["classical"]["omega_upper"][:, p])
    mean_tau = np.nanmean(tau_int_omega_classical, axis=0)
    top3_idx = np.argsort(-mean_tau)[:3]

    combined = {tag: [] for tag in ARMS}
    for seed in seeds:
        for tag in ARMS:
            base = per_seed[seed][tag]["base_features"]
            omega_sel = per_seed[seed][tag]["omega_upper"][:, top3_idx]
            combined[tag].append(np.concatenate([base, omega_sel], axis=1))

    standardized = {}
    for tag in ARMS:
        pooled = np.concatenate(combined[tag], axis=0)
        mu = pooled.mean(axis=0)
        sd = pooled.std(axis=0)
        sd[sd < 1e-12] = 1.0
        standardized[tag] = [(X - mu) / sd for X in combined[tag]]

    extended_names = feature_names + ["omega_top1", "omega_top2", "omega_top3"]
    omega_top1_col = extended_names.index("omega_top1")
    return standardized, omega_top1_col


def lagged_pairs(X, lag):
    return X[: len(X) - lag], X[lag:]


def vamp2_score_torch(chi0, chi1, ridge=1e-6):
    """VAMP-2 score, centered within the given batch (standard VAMPnet
    convention -- the instantaneous mean of a feature function is a free
    nuisance parameter, not part of the kinetic content)."""
    n = chi0.shape[0]
    chi0c = chi0 - chi0.mean(dim=0, keepdim=True)
    chi1c = chi1 - chi1.mean(dim=0, keepdim=True)
    k = chi0.shape[1]
    eye = torch.eye(k, dtype=chi0.dtype)
    C00 = chi0c.T @ chi0c / n + ridge * eye
    C11 = chi1c.T @ chi1c / n + ridge * eye
    C01 = chi0c.T @ chi1c / n

    def inv_sqrt(C):
        w, V = torch.linalg.eigh(C)
        w = torch.clamp(w, min=ridge)
        return V @ torch.diag(1.0 / torch.sqrt(w)) @ V.T

    M = inv_sqrt(C00) @ C01 @ inv_sqrt(C11)
    return torch.sum(M * M)


class Chi(nn.Module):
    """2-layer MLP, 32 units, as pre-registered."""

    def __init__(self, d_in, k):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 32), nn.ELU(),
            nn.Linear(32, 32), nn.ELU(),
            nn.Linear(32, k),
        )

    def forward(self, x):
        return self.net(x)


def train_vampnet(X0_train, X1_train, d_in, k, seed, epochs=2000, lr=1e-3, weight_decay=1e-4):
    torch.manual_seed(seed)
    chi = Chi(d_in, k).double()
    opt = torch.optim.Adam(chi.parameters(), lr=lr, weight_decay=weight_decay)
    X0_t = torch.tensor(X0_train, dtype=torch.float64)
    X1_t = torch.tensor(X1_train, dtype=torch.float64)
    last_score = None
    for epoch in range(epochs):
        opt.zero_grad()
        score = vamp2_score_torch(chi(X0_t), chi(X1_t))
        loss = -score
        loss.backward()
        opt.step()
        last_score = float(score.detach())
    return chi, last_score


def tica_held_out_score(X_train_list, X_held, lag):
    eigvals, eigvecs = solve_tica(X_train_list, lag)
    top_k = eigvecs[:, :K]
    Y_held = X_held @ top_k
    Y0, Y1 = lagged_pairs(Y_held, lag)
    score = vamp2_score_torch(
        torch.tensor(Y0, dtype=torch.float64), torch.tensor(Y1, dtype=torch.float64))
    return float(score)


def vampnet_held_out_score(chi, X_held, lag):
    X0, X1 = lagged_pairs(X_held, lag)
    with torch.no_grad():
        chi0 = chi(torch.tensor(X0, dtype=torch.float64))
        chi1 = chi(torch.tensor(X1, dtype=torch.float64))
        score = vamp2_score_torch(chi0, chi1)
    return float(score)


def r2_omega_top1(chi, X, omega_top1_col):
    with torch.no_grad():
        Y = chi(torch.tensor(X, dtype=torch.float64)).numpy()
    s = X[:, omega_top1_col]
    design = np.concatenate([Y, np.ones((len(s), 1))], axis=1)
    coeffs, _, _, _ = np.linalg.lstsq(design, s, rcond=None)
    pred = design @ coeffs
    ss_res = np.sum((s - pred) ** 2)
    ss_tot = np.sum((s - s.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=str,
                         default=str(Path("/private/tmp/claude-501/s/755394729809/scratchpad/slow_mode_tica_raw")))
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=2000)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    seeds = SEEDS_SAMPLE
    per_seed = load_raw(raw_dir, seeds)
    standardized, omega_top1_col = build_standardized_features(per_seed, seeds)

    results = {}
    for tag in ARMS:
        print(f"\n=== VAMPnet fallback check, arm={tag}, lag={LAG}, k={K} ===")
        d_in = standardized[tag][0].shape[1]
        tica_scores, vampnet_scores = [], []
        tica_r2s, vampnet_r2s = [], []
        for held_out in range(len(seeds)):
            train_idx = [i for i in range(len(seeds)) if i != held_out]
            X_train_list = [standardized[tag][i] for i in train_idx]
            X_held = standardized[tag][held_out]

            tica_score = tica_held_out_score(X_train_list, X_held, LAG)
            tica_scores.append(tica_score)

            X0_train = np.concatenate([lagged_pairs(X, LAG)[0] for X in X_train_list], axis=0)
            X1_train = np.concatenate([lagged_pairs(X, LAG)[1] for X in X_train_list], axis=0)
            chi, train_score = train_vampnet(
                X0_train, X1_train, d_in, K, seed=1234 + held_out, epochs=args.epochs)
            vn_score = vampnet_held_out_score(chi, X_held, LAG)
            vampnet_scores.append(vn_score)

            vampnet_r2s.append(r2_omega_top1(chi, X_held, omega_top1_col))

            print(f"  held_out=seed[{held_out}] ({seeds[held_out]}): "
                  f"TICA held-out VAMP-2={tica_score:.4f}  "
                  f"VAMPnet train VAMP-2={train_score:.4f}  "
                  f"VAMPnet held-out VAMP-2={vn_score:.4f}")

        mean_tica = float(np.mean(tica_scores))
        mean_vampnet = float(np.mean(vampnet_scores))
        spread_tica = float(np.std(tica_scores))
        margin = mean_vampnet - mean_tica
        advance = margin > spread_tica

        print(f"  mean TICA held-out VAMP-2:    {mean_tica:.4f}")
        print(f"  mean VAMPnet held-out VAMP-2: {mean_vampnet:.4f}")
        print(f"  TICA seed-to-seed spread (std): {spread_tica:.4f}")
        print(f"  margin (VAMPnet - TICA): {margin:.4f}")
        print(f"  secondary: VAMPnet held-out R^2(omega_top1): "
              f"{[round(r, 3) for r in vampnet_r2s]}, mean={np.mean(vampnet_r2s):.3f}")
        print(f"  VERDICT: {'ADVANCE -- VAMPnet held-out score beats linear TICA by more than its seed spread' if advance else 'DO NOT ADVANCE -- no nonlinear slow mode found beyond linear TICA at this run length'}")

        results[tag] = {
            "lag": LAG, "k": K,
            "tica_held_out_scores": tica_scores,
            "vampnet_held_out_scores": vampnet_scores,
            "vampnet_held_out_r2_omega_top1": vampnet_r2s,
            "mean_tica": mean_tica, "mean_vampnet": mean_vampnet,
            "spread_tica": spread_tica, "margin": margin,
            "advance": bool(advance),
        }

    out_path = Path(args.out) if args.out else REPO_ROOT / "examples" / "vampnet_fallback_check_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
