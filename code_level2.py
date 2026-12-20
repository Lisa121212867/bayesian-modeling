from pathlib import Path
import argparse
import csv
import math
import re
from collections import Counter
import numpy as np
from scipy.special import ndtr, ndtri, log_ndtr
from scipy.optimize import minimize
from scipy.stats import beta, binom, binomtest, fisher_exact

FILE = Path(__file__).resolve().parent
SHOW = True
VAR_PRIOR = 2.113 # calculated with level 1
MU_PRIOR = -0.607 # calculated with level 1
INPUT = "Trial,S1_A_val,S1_A_var,S1_B_val,S1_B_var,S2_A_val,S2_A_var,S2_B_val,S2_B_var"
OUTPUT = "Group,Level," + INPUT + ",Decision (S1>S2)"
# each line gives (A1, vA1, B1, vB1, A2, vA2, B2, vB2)
# candidat S2 is the reference 
# both candidats have the same variance for each info (statements and votes)
CONDITIONS = {}
for i in (-1, 1):
    for b, vb, rep in [(-6, .5, 100), (-4, .5, 300), (-2, .5, 100), (-2, .25, 100)]:
        CONDITIONS[(2*i, .25, b*i, vb, 0, .25, 0, vb)] = rep


def plan():
    rows = list(Counter(CONDITIONS).elements())
    seed = 20261219 # fisher-yates reproductible
    for i in range(len(rows)-1, 0, -1):
        seed = (1664525*seed + 1013904223) % 2**32
        j = (i+1)*seed // 2**32
        rows[i], rows[j] = rows[j], rows[i]
    return rows


def write_plan():
    text = INPUT + "\r\n"
    for i, row in enumerate(plan(), 1):
        text += str(i) + "," + ",".join(format(x, "g") for x in row) + "\r\n"
    path = FILE / "G12_level_02_input.csv"
    if path.exists() and path.read_bytes() != text.encode("ascii"):
        raise ValueError("the existing csv differed from the plan; please move it")
    path.write_bytes(text.encode("ascii"))
    print(path)


# 1. general model - for one given candidate, posterior is gaussian
def weight(va, vb, t=VAR_PRIOR):
    """coef for statement, vote and prior of the a posteriori mean"""
    if not (math.isfinite(t) and t > 0 and .01 <= va <= 64 and .01 <= vb <= 64):
        raise ValueError("please verify all the variances")
    precisions = np.array([1/va, 1/vb, 1/t])
    return precisions / precisions.sum()


def gen_prob(row, mu=MU_PRIOR, t=VAR_PRIOR):
    """give exact P(choice 1)"""
    a1, va1, b1, vb1, a2, va2, b2, vb2 = row
    u1, w1, h1 = weight(va1, vb1, t)
    u2, w2, h2 = weight(va2, vb2, t)
    mean = u1*a1 + w1*b1 - u2*a2 - w2*b2 + (h1-h2)*mu
    variance = u1**2*va1 + w1**2*vb1 + u2**2*va2 + w2**2*vb2
    return ndtr(mean / np.sqrt(variance))


def prediction(row):
    """for paired variances between candidates S1 et S2"""
    a, va, b, vb, c, vc, d, vd = row
    if va != vc or vb != vd:
        raise ValueError("please use gen_prob for unpaired variances")
    r = vb / va
    return ndtr((r*(a-c) + (b-d)) / np.sqrt(2*(va*r*r + vb)))


# 2. Reading brut export or one row between "" 
def rows_csv(path):
    """this reads all the rows in the csv obtained from the agent"""
    if path.suffix.lower() != ".csv":
        raise ValueError("where is the csv?")
    with path.open("r", encoding="utf-8-sig", newline="") as flux:
        for row in csv.reader(flux):
            if not any(x.strip() for x in row):
                continue
            if len(row) == 1:
                row = next(csv.reader([row[0]]))
            yield [x.strip() for x in row]


def read(path):
    rows = rows_csv(path)
    titre = next(rows, [])
    def normalize(name):
        return re.sub(r"\s+", "", name).lower()
    if list(map(normalize, titre)) != list(map(normalize, OUTPUT.split(","))):
        raise ValueError("we need the csv experiment_results with group, level, decision S1>S2")
    success, effectifs, ids = Counter(), Counter(), set()
    for i, row in enumerate(rows, 2):
        if len(row) != 12 or row[0].upper() != "G12" or row[1].lower() not in ("level_02","level_2"):
            raise ValueError(f"row {i}: please verify the number of columns (should be = 12), and G12/level_02")
        ident, *stim, y = map(float, row[2:])
        if not ident.is_integer() or not 1 <= ident <= sum(CONDITIONS.values()) or ident in ids:
            raise ValueError(f"row {i}: problem with this trial")
        if y not in (0, 1) or tuple(stim) not in CONDITIONS:
            raise ValueError(f"row {i}: problem with the parameters of this trial")
        ids.add(ident)
        effectifs[tuple(stim)] += 1
        success[tuple(stim)] += int(y)
    if dict(effectifs) != CONDITIONS:
        raise ValueError(f"you changed the plan. please fix that, we need the 1 200 trials")
    return success

def choose():
    """ selecting the csv """
    csv = [
        p for p in FILE.glob("*.csv")
        if "experiment_results" in p.name.lower()
    ]

    if len(csv) == 0:
        raise FileNotFoundError("no file found")

    if len(csv) > 1:
        raise ValueError("more than one file has 'experiment_results' in its name. keep only one")

    return csv[0]


# 3. comportemental estimation of the values with the agent

def ajust(success):
    """this fits a binomial probit model by MLE, without an intercept (the model assumes symmetry)"""    
    rows = [l for l in CONDITIONS if l[3] == .5]
    X = np.array([[l[0]-l[4], l[2]-l[6]] for l in rows], dtype=float)
    k = np.array([success[l] for l in rows])
    n = np.array([CONDITIONS[l] for l in rows])
    # two linearly independent directions with both response types guarantee a finite and unique MLE  
    mixtes = X[(k > 0) & (k < n)]
    if len(mixtes) < 2 or np.linalg.matrix_rank(mixtes) < 2:
        raise ValueError("not enough mixed responses")
    def criterion(coef):
        z = X @ coef
        lp, lq = log_ndtr(z), log_ndtr(-z)
        logphi = -.5*z*z - .5*np.log(2*np.pi)
        nll = -(k @ lp + (n-k) @ lq)
        grad = X.T @ ((n-k)*np.exp(logphi-lq) - k*np.exp(logphi-lp))
        return nll/n.sum(), grad/n.sum()
    opt = minimize(criterion, np.zeros(2), jac=True, method="BFGS", options={"gtol":1e-10})
    if not np.isfinite(opt.fun) or np.linalg.norm(opt.jac) > 1e-6:
        raise RuntimeError("we couldn't optimize, sorry")
    return opt.x, -opt.fun*n.sum()


def clopper_pearson(k, n, alpha=.05):
    """two-sided clopper-pearson binomial confidence interval"""
    lo = 0. if k == 0 else beta.ppf(alpha/2, k, n-k+1)
    hi = 1. if k == n else beta.isf(alpha/2, k+1, n-k)
    return lo, hi


def fold_conditions(success):
    """this reverses responses for A = -2 then combines mirror conditions"""
    grouped = {}
    for row, n in CONDITIONS.items():
        a, _, b, vb = row[:4]
        key = (vb, int(b * np.sign(a)))
        grouped.setdefault(key, []).append(
            (success[row] if a > 0 else n - success[row], n)
        )
    return grouped


def total(pair):
    """sum the numbers of successes and trials across mirror conditions"""
    return tuple(map(sum, zip(*pair)))


def ratio_interval(pairs):
    """conservative confidence interval for the weight ratio R.
    the interval is obtained by projecting three simultaneous binomial confidence intervals

    after reflecting the mirror conditions:
        z(b) = 2 * beta_A + b * beta_B

    where:
        g = z(-4)
        d = (z(-2) - z(-6)) / 2 = 2 * beta_B

    thus:
        R = 2 + g / d
    """
    z = {
        b: ndtri(
            clopper_pearson(
                *total(pairs[.5, b]),
                alpha=.05 / 3
            )
        )
        for b in (-6, -4, -2)
    }

    denominator_low = (z[-2][0] - z[-6][1]) / 2
    denominator_high = (z[-2][1] - z[-6][0]) / 2

    # return an uninformative interval if the denominator is not bounded <= 0 or if required bounds are infinite
    if (
        denominator_low <= 0
        or not np.isfinite([
            denominator_low,
            denominator_high,
            *z[-4]
        ]).all()
    ):
        return -np.inf, np.inf

    bounds = [
        2 + g / denominator
        for g in z[-4]
        for denominator in (denominator_low, denominator_high)
    ]

    return min(bounds), max(bounds)


# 4. determine the number of trials before data collection

def assurance(flank=100, center=300, margin=.25):
    """compute the prob assuming R = 2 that the confidence interval is entirely contained in 2 -+ margin"""

    def lower_bounds(n):
        k = np.arange(n + 1)
        return np.r_[
            -np.inf,
            ndtri(beta.ppf(.05 / 6, k[1:], n - k[1:] + 1))
        ]

    n, m = 2 * flank, 2 * center
    flank_lower, center_lower = lower_bounds(n), lower_bounds(m)

    # reversing successes/failures for the left flank gives it the same distribution as the right one
    p = ndtr(2 / np.sqrt(3))
    flank_prob = binom.pmf(np.arange(n + 1), n, p)
    center_prob = binom.pmf(np.arange(m + 1), m, .5)
    denominator_min = (
        flank_lower[:, None] + flank_lower[None, :]
    ) / 2
    masses = np.outer(flank_prob, flank_prob)

    # Infinite bounds make the resulting interval uninformative.
    denominator_min[-1, :] = -np.inf
    denominator_min[:, -1] = -np.inf

    order = np.argsort(denominator_min.ravel())

    cumulative = np.r_[
        np.cumsum(masses.ravel()[order][::-1])[::-1],
        0.
    ]

    threshold = np.maximum(
        -center_lower,
        -center_lower[::-1]
    ) / margin

    indices = np.searchsorted(
        denominator_min.ravel()[order],
        threshold
    )

    return center_prob @ cumulative[indices]


def summary(success, coef, ll):
    pairs = fold_conditions(success)
    low, high = ratio_interval(pairs)
    a, b = coef

    output = [
        "G12 Cog-SUP - Level 02",
        "1.200 trials: 1.000 for the ratio and 200 controls.",
        f"Free probit model without an intercept: "
        f"beta_A = {a:.6f}, beta_B = {b:.6f}.",
        f"Log-likelihood (1.000 choices) = {ll:.5f}."
    ]

    if b > 0 and a > 0:
        ratio = a / b

        output += [
            f"Estimated A/B R = {ratio:.5f}. "
            f"Conservative CI (at least 95%) [{low:.5f}, {high:.5f}].",
            f"Relative cue weights, excluding the prior: "
            f"A = {a / (a + b):.5f}, "
            f"B = {b / (a + b):.5f}.",
            f"Vote PSE for A = +2: {-2 * ratio:.4f} | "
            f"for A = -2: {2 * ratio:.4f}.",
            f"Does the CI contain 2? {low <= 2 <= high}. "
            f"Does the CI contain 1? {low <= 1 <= high}.",
            f"Is the CI entirely within [1.75, 2.25]? "
            f"{low >= 1.75 and high <= 2.25}."
        ]

        if not (1 < ratio < 3):
            output.append(
                "Warning: the fitted PSE is at the boundary "
                "or outside the sampled range."
            )

    else:
        output.append("A slope is zero or negative. Do not interpret the ratio as positive cue weights.")

    output += [
        "",
        "Ideal observer predictions, distinct from empirical estimates:",
        "R = 2, PSE = -4 and +4 "
        "Relative cue weights: A = 2/3 and B = 1/3",

        "Using the prior variance estimated in Level 01, "
        "the A, B and prior coefficients for each candidate are: "
        + ", ".join(f"{x:.5f}" for x in weight(.25, .5))
        + ".",

        "",
        "Planned checks. Some tests use overlapping data.",
        "Individual p-values are two-sided and uncorrected. "
        "Adjusted p-values use Bonferroni correction across 8 tests."
    ]

    tests = []

    for (vb, x), pair in sorted(pairs.items()):
        (u, n), (v, m) = pair
        tests.append((
            f"Mirror symmetry, vB={vb}, oriented B={x}",
            fisher_exact([[u, n - u], [v, m - v]])[1]
        ))

    for key, name, p in [
        ((.5, -4), "Target compensation", .5),
        ((.25, -2), "Equal-weight control", .5),
        ((.5, -6), "Left flank", ndtr(-2 / np.sqrt(3))),
        ((.5, -2), "Right flank", ndtr(2 / np.sqrt(3)))
    ]:
        k, n = total(pairs[key])
        tests.append((
            f"{name} ({k}/{n}, prediction {p:.4f})",
            binomtest(k, n, p).pvalue
        ))

    for name, p in tests:
        adjusted_p = min(1, p * len(tests))
        output.append(
            f"{name}: p = {p:.5g}, adjusted p = {adjusted_p:.5g}."
        )

    if any(p * len(tests) < .05 for _, p in tests[:4]):
        output.append(
            "Evidence against mirror symmetry. "
            "Inspect the 8 proportions before interpreting the CI."
        )

    output += [
        "A non-significant test does not prove equality.",
        "The ratio CI assumes a linear probit model without "
        "an intercept and independent trials.",
        "The error bars in the figure are pointwise 95% "
        "Clopper-Pearson confidence intervals for the proportions."
    ]

    return "\n".join(output)


def figure(path, success=None, coef=None):
    """Create one figure with two panels.
    If no data are provided, plot theoretical predictions only.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = ["#006D77", "#A84116"]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10.5, 4.75),
        sharey=True
    )

    fig.subplots_adjust(
        left=.085,
        right=.98,
        bottom=.245,
        top=.81,
        wspace=.16
    )

    theoretical = success is None

    title = (
        "Model predictions only"
        if theoretical
        else "G12 / Statements and votes"
    )

    fig.text(
        .085, .93,
        title,
        fontsize=15,
        weight="bold",
        color="#19334C"
    )

    if not theoretical and min(coef) > 0:
        low, high = ratio_interval(fold_conditions(success))

        fig.text(
            .98, .93,
            f"Estimated A/B = {coef[0] / coef[1]:.2f} | "
            f"95% CI [{low:.2f}, {high:.2f}]",
            ha="right",
            fontsize=11,
            color="#19334C"
        )

    for ax, a, color in zip(axes, [2, -2], colors):
        x = np.linspace(-2 * a - 3, -2 * a + 3, 401)

        ax.set_title(
            f"Statement difference A = {a:+d}",
            fontsize=12,
            color=color,
            pad=9
        )

        ax.axhline(.5, ls=":", color="#657B8B", lw=1.2)
        ax.axvline(-2 * a, ls=":", color="#657B8B", lw=1.2)

        ax.plot(
            x,
            ndtr((2 * a + x) / np.sqrt(3)),
            color="#394657",
            ls="--",
            lw=1.9,
            zorder=2
        )

        if not theoretical:
            ax.plot(
                x,
                ndtr(coef[0] * a + coef[1] * x),
                color=color,
                lw=2.2,
                zorder=1
            )

            if min(coef) > 0:
                ax.plot(
                    -a * coef[0] / coef[1],
                    .5,
                    marker="x",
                    ms=9,
                    mew=2,
                    color=color,
                    zorder=6
                )

        for condition, n in CONDITIONS.items():
            if condition[0] != a:
                continue

            is_target = condition[3] == .5
            point_color = color if is_target else "#5B4689"

            if theoretical:
                y = prediction(condition)
                error = None

            else:
                y = success[condition] / n

                low, high = clopper_pearson(
                    success[condition],
                    n
                )

                error = [[y - low], [high - y]]

            ax.errorbar(
                condition[2],
                y,
                yerr=error,
                fmt="o" if is_target else "s",
                color=point_color,
                mfc=point_color if is_target else "white",
                mew=1.6,
                ms=6,
                capsize=3,
                zorder=5
            )

        ax.set(
            xlim=(x[0], x[-1]),
            ylim=(-.025, 1.025),
            xticks=np.arange(x[0], x[-1] + 1),
            yticks=[0, .25, .5, .75, 1],
            xlabel="Vote difference B (S1 − S2)"
        )

        ax.tick_params(length=0, pad=6)
        ax.xaxis.labelpad = 8

        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)

        for side in ["bottom", "left"]:
            ax.spines[side].set_color("#A3B4BE")

    axes[0].set_ylabel(
        "Probability of judging S1 further right",
        labelpad=9
    )

    handles = [
        Line2D(
            [], [],
            color="#394657",
            ls="--",
            label="Ideal observer (2:1)"
        ),
        Line2D(
            [], [],
            color="#384E60",
            ls="",
            marker="o",
            label="Target" if theoretical else "Observed (95% CI)"
        ),
        Line2D(
            [], [],
            color="#5B4689",
            ls="",
            marker="s",
            mfc="white",
            label="Equal reliability"
        )
    ]

    if not theoretical:
        handles += [
            Line2D(
                [], [],
                color="#384E60",
                label="Free probit fit"
            ),
            Line2D(
                [], [],
                color="#384E60",
                marker="x",
                ls="",
                label="Fitted PSE"
            )
        ]

    fig.legend(
        handles=handles,
        ncol=len(handles),
        loc="lower center",
        frameon=False,
        bbox_to_anchor=(.5, .015),
        fontsize=10,
        columnspacing=1.5
    )

    for extension in (".pdf", ".png"):
        fig.savefig(
            path.with_suffix(extension),
            dpi=300,
            facecolor="white"
        )

    if SHOW:
        plt.show()
    else:
        plt.close(fig)


def analyze(path):
    success = read(path)
    coef, ll = ajust(success)

    output_dir = path.parent / ("analysis_" + path.stem)
    output_dir.mkdir(exist_ok=True)

    text = summary(success, coef, ll)
    print(text)

    (output_dir / "summary.txt").write_text(
        text + "\n",
        encoding="utf-8-sig"
    )

    with (output_dir / "conditions.csv").open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "condition",
            *INPUT.split(",")[1:],
            "n",
            "k",
            "p_obs",
            "CI_low",
            "CI_high",
            "p_ideal",
            "p_fit"
        ])

        for condition, n in CONDITIONS.items():
            k = success[condition]
            is_target = condition[3] == .5

            fit = (
                ndtr(coef @ [condition[0], condition[2]])
                if is_target
                else ""
            )

            writer.writerow([
                "target" if is_target else "control",
                *condition,
                n,
                k,
                k / n,
                *clopper_pearson(k, n),
                prediction(condition),
                fit
            ])

    print("Results saved in", output_dir)
    figure(output_dir / "psychometric_curve", success, coef)


def main():
    global SHOW
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-display",
        "--sans-fenetre",
        action="store_true",
        dest="no_display"
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--budget", action="store_true")
    mode.add_argument(
        "--theory",
        "--theorie",
        action="store_true",
        dest="theory"
    )

    args = parser.parse_args()
    SHOW = SHOW and not args.no_display

    if args.plan:
        write_plan()

    elif args.budget:
        for flank, center in [
            (100, 100),
            (100, 200),
            (100, 250),
            (100, 300),
            (200, 200)
        ]:
            total_trials = 4 * flank + 2 * center + 200

            print(
                f"{total_trials} trials, flank {flank}, "
                f"center {center}, controls 2 x 100: "
                f"{assurance(flank, center):.4%}"
            )

    elif args.theory:
        figure(FILE / "theoretical_predictions")
        
    else:
        analyze(choose())

if __name__ == "__main__":
    main()