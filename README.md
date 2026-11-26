# Pricing d'un Call européen par Monte-Carlo (Black-Scholes)

TP de Probabilités Numériques : estimation du prix d'un call européen sous le modèle de Black-Scholes par simulation de Monte-Carlo, avec comparaison de plusieurs techniques de **réduction de variance** et validation par la **formule fermée**.

## Contenu du dépôt

| Fichier | Description |
|---|---|
| `pricing_call_vanille.py` | Script autonome : formule fermée, pricer Monte-Carlo, tests et tracé de la convergence |
| `Pricing_vanille_simulation.ipynb` | Notebook de présentation avec commentaires et résultats |

## Modèle

Sous la mesure risque-neutre $\mathbb{Q}$, avec un rendement en dividendes continu $q$ :

$$dS_t = (r-q)\,S_t\,dt + \sigma S_t\,dW_t^{\mathbb{Q}}$$

La solution exacte (Itô) permet de simuler $S_T$ directement, **sans discrétisation en temps** :

$$S_T = S_0 \exp\!\Big[\big(r - q - \tfrac12\sigma^2\big)T + \sigma\sqrt{T}\,Z\Big], \qquad Z \sim \mathcal{N}(0,1)$$

Le prix du call est l'espérance du payoff actualisé :

$$C = e^{-rT}\,\mathbb{E}^{\mathbb{Q}}\big[(S_T-K)^+\big]$$

Le paramètre $\mu$ (drift historique) n'intervient pas : il est absorbé par le changement de mesure (Girsanov).

### Formule fermée (référence)

$$C = S_0 e^{-qT}N(d_1) - K e^{-rT}N(d_2), \qquad
d_1 = \frac{\ln(S_0/K) + (r-q+\tfrac12\sigma^2)T}{\sigma\sqrt{T}}, \quad d_2 = d_1 - \sigma\sqrt{T}$$

## Méthodes implémentées

- **MC naïf** : moyenne empirique du payoff actualisé.
- **Variables antithétiques** : on utilise les paires $(Z, -Z)$, puis on moyenne les payoffs de chaque paire.
- **Variable de contrôle** : on utilise $e^{-rT}S_T$, d'espérance exacte $S_0e^{-qT}$ (propriété de martingale du spot actualisé). Le coefficient optimal est $c = \mathrm{Cov}(X, Y)/\mathrm{Var}(Y)$.
- **Antithétiques + contrôle** : combinaison des deux.

L'intervalle de confiance à 95 % est donné par $\hat C \pm 1.96 \cdot \mathrm{SE}$.

## Résultats

Paramètres : $S_0 = 100$, $K = 100$, $T = 1$ an, $r = 3\%$, $\sigma = 20\%$, $q = 0$, $N = 200\,000$ trajectoires, `seed=42`.

| Méthode | Prix | Erreur standard | IC 95 % |
|---|---|---|---|
| **Formule fermée** | **9.4134** | n/a | n/a |
| MC naïf | 9.4281 | 0.0318 | ±0.0623 |
| MC + antithétiques | 9.4375 | 0.0237 | ±0.0465 |
| MC + contrôle seul | 9.4297 | 0.0130 | ±0.0255 |
| MC + antithétiques + contrôle | 9.4279 | 0.0182 | ±0.0357 |

Toutes les estimations contiennent la valeur exacte dans leur intervalle de confiance. La variable de contrôle seule donne ici l'erreur standard la plus faible. Une seule graine ne permet pas de conclure sur le biais : pour cela, il faut répéter l'expérience sur plusieurs graines.

Le script trace aussi la décroissance de l'erreur standard en fonction de $N$ (échelle log-log), à comparer à la pente théorique en $N^{-1/2}$.

## Installation et utilisation

```bash
git clone https://github.com/piotonyanis-stack/pde-convection-diffusion-fem.git
cd pde-convection-diffusion-fem
pip install numpy scipy matplotlib
python pricing_call_vanille.py
```

Utilisation du pricer dans votre propre code :

```python
from pricing_call_vanille import bs_call, mc_bs_call

ref = bs_call(S0=100, K=100, T=1.0, r=0.03, q=0.0, sigma=0.2)
price, se = mc_bs_call(100, 100, 1.0, 0.03, 0.2, q=0.0,
                       n_paths=200_000, antithetic=True, control_variate=True)
print(ref, price, se)
```

> **Attention à l'ordre des arguments** : `mc_bs_call(S0, K, T, r, sigma, q=0., ...)` prend `sigma` avant `q`, contrairement à `bs_call(S0, K, T, r, q, sigma)`. Utilisez des arguments nommés pour éviter toute inversion.

## Pistes d'extension

- Pricing sous **Heston** (schéma QE d'Andersen, Euler *full truncation*) et comparaison avec la formule semi-analytique.
- Calcul des **Greeks** (différences finies avec nombres aléatoires communs, méthode pathwise).
- Options path-dependent (asiatiques, barrières) et contrôle par le prix d'une option géométrique.
- Lien avec une résolution **EDP** de Black-Scholes (différences finies ou éléments finis).

## Références

- F. Black, M. Scholes, *The Pricing of Options and Corporate Liabilities*, 1973.
- P. Glasserman, *Monte Carlo Methods in Financial Engineering*, Springer, 2004.
- L. Andersen, *Efficient Simulation of the Heston Stochastic Volatility Model*, 2008.

## Auteur

Piotonyanis, TP de Probabilités Numériques.
