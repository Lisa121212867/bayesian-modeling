from pathlib import Path
import sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import minimize

V1, V2 = 0.01, 64
N_POSITIONS = {1: 21, 2: 11}
REPS = 60

def load_passes(folder, args):
    """Un CSV de réponses par passage."""
    paths = [Path(arg) for arg in args] if args else sorted(folder.glob("*.csv"))
    passes = {}
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"Fichier introuvable : {path}")
        if not args and path.name.lower() in ("exp_passage_1.csv", "exp_passage_2.csv"):
            continue
        try:
            d = pd.read_csv(path).rename(columns={"Decision (S1>S2)": "c"})
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
            if args:
                raise SystemExit(f"CSV illisible : {path}")
            continue
        if not {"S1_val", "S1_var", "S2_val", "S2_var", "c"}.issubset(d.columns):
            if args:
                raise SystemExit(f"{path.name} ne contient pas les stimuli et les décisions du niveau 1.")
            continue

        counts = d.groupby("S1_val").size()
        number = next((i for i in N_POSITIONS if path.stem.lower().endswith(f"passage_{i}")), None)
        if number is None:
            number = next((i for i, n in N_POSITIONS.items() if len(counts) == n), None)
        if number is None or len(counts) != N_POSITIONS[number] or not counts.eq(REPS).all():
            raise SystemExit(f"{path.name} : grille inattendue ou incomplète. "
                             "Vérifie que le fichier contient les résultats d'un seul passage.")
        passes[number] = (path, d)

    return passes


def model(x1, v1, x2, v2, mu0, v0):
    w1, w2, den = model_weights(v1, v2, v0)
    num = w1 * x1 - w2 * x2 + (w2 - w1) * mu0 # si on prend des variances égales, le poids du prior serait ici nul. On prend donc au contraire des valeurs très éloignées pour renforcer son principe discriminant entre les deux candidats.
    return num / den

def model_weights(v1, v2, v0):
    tau0,tau1,tau2 = 1 / v0, 1 / v1, 1 / v2 # precision = inverse de la variance
    w1,w2 = tau1 / (tau1 + tau0), tau2 / (tau2 + tau0) # les poids sont les ratios des précisions sur la précision totale
    den = np.sqrt(w1**2 * v1 + w2**2 * v2)
    return w1, w2, den

def psychometric_model(x1, v1, x2, v2, mu0, v0):
    return norm.cdf(model(x1, v1, x2, v2, mu0, v0))

def psychometric_bounds_second_pass(mu0, v0, v1, v2, p_min=0.1, p_max=0.9):
    # Pour x1 = x2 = x, P(c=1) = Phi((w1 - w2) * (x - mu0) / den).
    w1, w2, den = model_weights(v1, v2, v0)
    slope = (w1 - w2) / den
    return mu0 + norm.ppf([p_min, p_max]) / slope


def fit_model(d):
    x1, v1, x2, v2, c = (d[k].values for k in ["S1_val", "S1_var", "S2_val", "S2_var", "c"])
    
    # on ajuste en minimisant la Negative Log-Likelihood
    def nll(p): 
        z = model(x1, v1, x2, v2, p[0], np.exp(p[1]))
        # Pour c=0, 1 - Phi(z) = Phi(-z). logcdf reste précis dans les queues.
        return -np.sum(norm.logcdf(np.where(c == 1, z, -z)))

    res = minimize(nll, x0=[0, 0], method="Nelder-Mead", options={"maxfev": 2000})
    if not res.success:
        raise RuntimeError(f"Échec de l'ajustement : {res.message}")
    return res.x[0], np.exp(res.x[1])


def analyse_pass(number, results_path, d):
    """Chaque estimation repose exclusivement sur les réponses de ce passage."""
    mu0, v0 = fit_model(d)
    print(f"Passage {number} ({results_path.name}) : mu0 = {mu0:.4f}, variance = {v0:.4f}")

    g = d.groupby("S1_val")["c"].agg(["mean", "count"]).reset_index()
    g["se"] = np.sqrt(g["mean"] * (1 - g["mean"]) / g["count"])

    # Figure
    xx = np.linspace(g.S1_val.min(), g.S1_val.max(), 400)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_title(f"Passage {number} — {len(d)} réponses\n"
                 rf"$\hat{{\mu}}_0 = {mu0:.4f}$    $\hat{{\sigma}}_0^2 = {v0:.4f}$")
    ax.errorbar(g.S1_val, g["mean"], yerr=1.96 * g["se"], fmt="o", capsize=3, label="données (IC 95 %)")
    ax.plot(xx, psychometric_model(xx, V1, xx, V2, mu0, v0), label="fit ML")
    ax.axhline(0.5, ls=":", c="gray")
    ax.axvline(mu0, ls="--", c="gray", label=f"$\\hat\\mu_0$ = {mu0:.2f}")
    ax.set_xlabel("x (position commune des deux candidats)")
    ax.set_ylabel("P(S1 jugé plus à droite)")
    ax.set_ylim(-0.02, 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_path.with_name(f"psychometrique_passage_{number}.pdf"))
    return mu0, v0


if __name__ == "__main__":
    passes = load_passes(Path(__file__).resolve().parent, sys.argv[1:])
    if not passes:
        raise SystemExit("Aucun CSV de résultats trouvé dans le dossier du niveau 1.")
    for number, (path, data) in sorted(passes.items()):
        analyse_pass(number, path, data)
    plt.show()
