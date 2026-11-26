import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# ----------------------------------------------------------------------
# Formules fermées du modèle Black-Scholes
# ----------------------------------------------------------------------
def bs_call(S0, K, T, r, q, sigma):
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

# ----------------------------------------------------------------------
# Solveur par Monte-Carlo 
# ----------------------------------------------------------------------

def mc_bs_call(S0, K, T, r, sigma, q=0., n_paths=200_000, seed=42,
               antithetic=True, control_variate=True):

    rng = np.random.default_rng(seed)
    n = n_paths // 2 if antithetic else n_paths
    Z = rng.standard_normal(n)
    if antithetic:
        Z = np.concatenate([Z, -Z])

    ST = S0 * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    disc = np.exp(-r * T)
    payoff = disc * np.maximum(ST - K, 0.0)

    if control_variate:
        # Contrôle : S_T actualisé, d'espérance connue S0*exp(-qT)
        ctrl = disc * ST
        c = np.cov(payoff, ctrl)[0, 1] / np.var(ctrl, ddof=1)
        payoff = payoff - c * (ctrl - S0 * np.exp(-q * T))

    if antithetic:  # on moyenne d'abord les paires (indépendantes entre elles)
        half = len(payoff) // 2
        payoff = 0.5 * (payoff[:half] + payoff[half:])

    price = payoff.mean()
    stderr = payoff.std(ddof=1) / np.sqrt(len(payoff))
    return price, stderr

# ----------------------------------------------------------------------
# Tests et tracés des erreurs
# ----------------------------------------------------------------------

S0, K, T, r, q, sigma = 100.0, 100.0, 1.0, 0.03, 0.0, 0.2
ref = bs_call(S0, K, T, r, q, sigma)

configs = [
    (False, False, "MC naïf", "o-"),
    (True, False, "MC + antithétiques", "s-"),
    (False, True, "MC + contrôle seul", "^-"),
    (True, True, "MC + antith. + contrôle", "d-"),
]

print(f"Formule fermée            : {ref:.4f}")
for av, cv, label, _ in configs:
    p, se = mc_bs_call(S0, K, T, r, sigma, q=q, n_paths=200_000, seed=42,
                       antithetic=av, control_variate=cv)
    print(f"{label:<26}: {p:.4f}  (SE {se:.4f}, IC95% ±{1.96 * se:.4f})")

n_grid = np.unique(np.geomspace(1_000, 200_000, 12, dtype=int))

fig, ax = plt.subplots(figsize=(8, 5))

for av, cv, label, style in configs:
    ses = [
        mc_bs_call(S0, K, T, r, sigma, q=q, n_paths=int(n), seed=42,
                   antithetic=av, control_variate=cv)[1]
        for n in n_grid
    ]
    ax.loglog(n_grid, ses, style, label=label)

# Pente théorique de référence en N^(-1/2)
ref_line = ses[0] * np.sqrt(n_grid[0] / n_grid)
ax.loglog(n_grid, ref_line, "--", color="gray", label=r"Référence $\propto N^{-1/2}$")

ax.set_title("Convergence de l'erreur standard (SE) d'un Call européen")
ax.set_xlabel("Nombre de tirages (N)")
ax.set_ylabel("Erreur standard (SE)")
ax.grid(True, which="both", linestyle=":", alpha=0.6)
ax.legend()
plt.tight_layout()
plt.show()