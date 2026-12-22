
from pathlib import Path
import sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from psychometric_curve import (
    N_POSITIONS, REPS, V1, V2, analyse_pass, load_passes, psychometric_bounds_second_pass,
)


here = Path(__file__).resolve().parent


def generate_experiment(start, stop, n_positions, reps):
    xs = np.linspace(start, stop, n_positions)
    rows = [(x, V1, x, V2) for x in xs for _ in range(reps)]
    df = pd.DataFrame(rows, columns=["S1_val", "S1_var", "S2_val", "S2_var"])
    df.insert(0, "Trial", np.arange(1, len(df) + 1))
    return df


def save_experiment(number, start, stop):
    df = generate_experiment(start, stop, N_POSITIONS[number], REPS)
    path = here / f"exp_passage_{number}.csv"
    df.to_csv(path, index=False)
    print(f"À envoyer à l'Observer : {path.name} ({len(df)} essais, de {start:.4f} à {stop:.4f})")


if __name__ == "__main__":
    passes = load_passes(here, sys.argv[1:])
    if not passes:
        save_experiment(1, -10, 10)
    else:
        for number, (path, data) in sorted(passes.items()):
            mu0, v0 = analyse_pass(number, path, data)
            # Seul le premier passage détermine la grille du second.
            if number == 1 and 2 not in passes:
                start, stop = psychometric_bounds_second_pass(mu0, v0, V1, V2)
                save_experiment(2, start, stop)
        plt.show()
