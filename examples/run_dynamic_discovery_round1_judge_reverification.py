"""Synthesis-judge independent re-verification of the three load-bearing
math facts in round 1. Pure numpy/scipy, no TF, seconds to run."""
import numpy as np
from scipy import stats

rng = np.random.default_rng(20261011)

# ---------------------------------------------------------------
# CHECK 1: Haar PX-DA shape. Under left-Haar dg/g on (R_{>0}, x),
# the generalized-Gibbs conditional is g^2 ~ Gamma(D/2, S_tot/2),
# NOT Gamma((D+1)/2, .). Toy: pi = N(0, I_D), orbit = global dilation,
# S_tot = ||x||^2, Jacobian exponent D. A single Haar move applied to an
# exact draw must leave the exact marginal ||x||^2 ~ chi^2_D invariant.
# ---------------------------------------------------------------
print("=== CHECK 1: Haar shape D/2 vs (D+1)/2 (judge's own re-derivation) ===")
D = 7
M = 400_000
x = rng.normal(size=(M, D))
S = np.sum(x ** 2, axis=1)
for label, shape in [("D/2", D / 2.0), ("(D+1)/2", (D + 1) / 2.0)]:
    g2 = rng.gamma(shape=shape, scale=2.0 / S)
    S_after = g2 * S                     # ||T_g x||^2
    ks = stats.kstest(S_after, "chi2", args=(D,))
    print(f"  shape={label:8s}  E[||x'||^2]={S_after.mean():.4f} (target {D})  "
          f"Var={S_after.var():.4f} (target {2*D})  KS p={ks.pvalue:.3g}")

# ---------------------------------------------------------------
# CHECK 2: MGP slot-swap acceptance ratio, brute force, independent of
# the tester's own log_joint. Only the Lambda-prior quadratic survives.
# log pi contributions that involve slot index: for each (h,j),
#   0.5*log(Psi[h,j]) + 0.5*log(tau_h) - 0.5*Psi[h,j]*tau_h*Lambda[h,j]^2
# plus Psi ~ iid Gamma(nu/2, nu/2) and the Eta/AlphaInd per-column terms.
# ---------------------------------------------------------------
print("\n=== CHECK 2: MGP slot-swap log_alpha closed form ===")
nf, ns, npv = 4, 9, 11
nu, a1, b1, a2, b2 = 3.0, 2.0, 1.0, 3.0, 1.0
nalpha = 5
# fake per-grid-point spatial precisions (SPD) and their log-dets
iWg = np.stack([(lambda A: A @ A.T + npv * np.eye(npv))(rng.normal(size=(npv, npv)))
                for _ in range(nalpha)])
detWg = np.array([-np.linalg.slogdet(iWg[a])[1] for a in range(nalpha)])  # log|W|
alphapw_w = rng.dirichlet(np.ones(nalpha))

def log_joint(Eta, Lam, Psi, Delta, Alpha):
    tau = np.cumprod(Delta)
    lj = 0.0
    # Lambda prior (the only tau-coupled term)
    lj += np.sum(0.5 * np.log(Psi)) + ns * np.sum(0.5 * np.log(tau))
    lj += -0.5 * np.sum(Psi * tau[:, None] * Lam ** 2)
    # Psi prior: iid Gamma(nu/2, nu/2)
    lj += np.sum((nu / 2 - 1) * np.log(Psi) - (nu / 2) * Psi)
    # Delta prior (untouched by the move, included for completeness)
    lj += (a1 - 1) * np.log(Delta[0]) - b1 * Delta[0]
    lj += np.sum((a2 - 1) * np.log(Delta[1:]) - b2 * Delta[1:])
    # Eta prior + AlphaInd prior, per column
    for h in range(nf):
        a = Alpha[h]
        lj += -0.5 * detWg[a] - 0.5 * Eta[:, h] @ iWg[a] @ Eta[:, h]
        lj += np.log(alphapw_w[a])
    return lj

worst = 0.0
for _ in range(300):
    Eta = rng.normal(size=(npv, nf)); Lam = rng.normal(size=(nf, ns))
    Psi = rng.gamma(2.0, 1.0, size=(nf, ns)); Delta = rng.gamma(3.0, 1.0, size=nf)
    Alpha = rng.integers(0, nalpha, size=nf)
    tau = np.cumprod(Delta)
    S = np.array([np.sum(Psi[k] * Lam[k] ** 2) for k in range(nf)])
    for h in range(nf):
        for h2 in range(h + 1, nf):
            E2, L2, P2, A2_ = Eta.copy(), Lam.copy(), Psi.copy(), Alpha.copy()
            E2[:, [h, h2]] = E2[:, [h2, h]]
            L2[[h, h2], :] = L2[[h2, h], :]
            P2[[h, h2], :] = P2[[h2, h], :]
            A2_[[h, h2]] = A2_[[h2, h]]
            analytic = -0.5 * (tau[h] - tau[h2]) * (S[h2] - S[h])
            brute = log_joint(E2, L2, P2, Delta, A2_) - log_joint(Eta, Lam, Psi, Delta, Alpha)
            worst = max(worst, abs(analytic - brute))
print(f"  max |log_alpha_analytic - brute-force delta log_joint| = {worst:.3e}  (expect < 1e-10)")

# ---------------------------------------------------------------
# CHECK 3: is the slot-swap test's monitored Gram matrix actually
# permutation-INVARIANT, as its own comment claims?
#   script uses G = Lambda @ Lambda.T  (nf x nf, upper triangle)
#   proposal pre-registered Omega = Lambda.T @ Lambda (ns x ns)
# ---------------------------------------------------------------
print("\n=== CHECK 3: is the monitored functional invariant under the move? ===")
Lam = rng.normal(size=(3, 8))
Lam_sw = Lam.copy(); Lam_sw[[0, 1], :] = Lam_sw[[1, 0], :]
iu3 = np.triu_indices(3)
G, G_sw = (Lam @ Lam.T)[iu3], (Lam_sw @ Lam_sw.T)[iu3]
Om, Om_sw = Lam.T @ Lam, Lam_sw.T @ Lam_sw
print(f"  script's  G=Lambda@Lambda.T  upper-tri  max|change under swap| = {np.max(np.abs(G - G_sw)):.3e}")
print(f"  proposal's Omega=Lambda.T@Lambda        max|change under swap| = {np.max(np.abs(Om - Om_sw)):.3e}")
# sign-flip null move on 2 of 3 rows
Lam_sf = Lam.copy(); Lam_sf[0] *= -1; Lam_sf[1] *= -1
G_sf = (Lam_sf @ Lam_sf.T)[iu3]
Om_sf = Lam_sf.T @ Lam_sf
print(f"  script's  G   under NULL sign-flip of 2/3 rows: max|change| = {np.max(np.abs(G - G_sf)):.3e}")
print(f"  proposal's Omega under NULL sign-flip of 2/3 rows: max|change| = {np.max(np.abs(Om - Om_sf)):.3e}")

# ---------------------------------------------------------------
# CHECK 4: Gamma-Beta ASIS, a=0 identity and the NCP precision/linear
# term, against an independent brute-force per-species construction.
# ---------------------------------------------------------------
print("\n=== CHECK 4: ASIS Prec/lin vs brute force, and the a=0 identity ===")
nc, nt, ns, ny = 3, 2, 5, 7
X = rng.normal(size=(ny, nc)); T = rng.normal(size=(ns, nt))
iD = rng.gamma(2.0, 1.0, size=(ny, ns)); S_res = rng.normal(size=(ny, ns))
A_ = rng.normal(size=(nc, nc)); iV = A_ @ A_.T + nc * np.eye(nc)
B_ = rng.normal(size=(nc * nt, nc * nt)); iUGamma = B_ @ B_.T + np.eye(nc * nt)

XtDX = np.einsum("ic,ij,ik->jck", X, iD, X)
Plik = np.einsum("jt,jf,jck->tcfk", T, T, XtDX).reshape(nt * nc, nt * nc)
blik = (X.T @ (iD * S_res) @ T).T.reshape(-1)
# brute force: regressor a_{(i,j),(t,c)} = X[i,c]*T[j,t], vec index t*nc+c
A_bf = np.zeros((ny * ns, nt * nc)); b_bf = np.zeros(nt * nc); w = np.zeros(ny * ns)
for i in range(ny):
    for j in range(ns):
        row = i * ns + j; w[row] = iD[i, j]
        for t in range(nt):
            for c in range(nc):
                A_bf[row, t * nc + c] = X[i, c] * T[j, t]
Plik_bf = A_bf.T @ (w[:, None] * A_bf)
blik_bf = A_bf.T @ (w * S_res.reshape(-1))
print(f"  max|Plik - brute| = {np.max(np.abs(Plik - Plik_bf)):.3e}")
print(f"  max|blik - brute| = {np.max(np.abs(blik - blik_bf)):.3e}")
# a=0 identity vs updateGammaV's own algebra
Beta = rng.normal(size=(nc, ns)); Gamma = rng.normal(size=(nc, nt))
Pcp = np.kron(T.T @ T, iV)
lin_cp = (iV @ (Beta - 0 * (Gamma @ T.T)) @ T).T.reshape(-1)
prod_prec = iUGamma + np.kron(T.T @ T, iV)
prod_lin = (np.einsum("ck,kj,jt->tc", iV, Beta, T)).reshape(-1)
print(f"  a=0: max|Prec - updateGammaV iSigmaGamma| = {np.max(np.abs((iUGamma + Pcp) - prod_prec)):.3e}")
print(f"  a=0: max|lin  - updateGammaV mg0 (mGamma=0)| = {np.max(np.abs(lin_cp - prod_lin)):.3e}")
