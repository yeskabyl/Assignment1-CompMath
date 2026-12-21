"""
Computational Mathematics, Assignment 1 (Set A): root finding.

Six methods written from scratch: Bisection, False Position, Fixed-Point,
Secant, Newton-Raphson and Muller. Each one is applied to problems P1-P4, and
Muller is also run on P1 from the starting points (2, 3, 4).

Running the script writes, next to this file:
    results.csv        one row per run (25 rows)
    iterations.csv     every approximation x_n of every run
    p1.png ... p4.png  step size against iteration number for each problem

Counting and stopping rules (the same for every method):
    * every newly computed approximation counts once; starting values do not;
    * stop as "converged" when f(x_n) == 0 or |x_n - x_(n-1)| < 1e-9;
    * stop as "max_iter" after 200 approximations;
    * stop as "failed" on division by zero;
    * stop as "diverged" on NaN/Inf or when |x_n| > 1e12.
"""

import cmath
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNG files without opening a window
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

TOL = 1e-9          # tolerance on the step size
MAX_ITER = 200      # maximum number of computed approximations
HUGE = 1e12         # |x_n| above this counts as divergence
OUT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# 1. Problems (Set A)
# ---------------------------------------------------------------------------
# Muller's method needs f at complex points, so exp and atan switch to cmath
# when they are given a complex number.

def exp(x):
    return cmath.exp(x) if isinstance(x, complex) else math.exp(x)


def atan(x):
    return cmath.atan(x) if isinstance(x, complex) else math.atan(x)


PROBLEMS = {
    "P1": {
        "title": r"$f(x) = x^3 - 3x^2 + 4x - 2$",
        "f": lambda x: x**3 - 3 * x**2 + 4 * x - 2,
        "df": lambda x: 3 * x**2 - 6 * x + 4,
        "g": lambda x: x - (x**3 - 3 * x**2 + 4 * x - 2),
        "a": -0.5, "b": 3.0, "x0": 2.2,
        # f(x) = (x - 1)((x - 1)^2 + 1)
        "roots": [1, 1 + 1j, 1 - 1j],
    },
    "P2": {
        "title": r"$f(x) = e^{-x} - x$",
        "f": lambda x: exp(-x) - x,
        "df": lambda x: -exp(-x) - 1,
        "g": lambda x: exp(-x),
        "a": 0.0, "b": 1.0, "x0": 0.5,
        # x e^x = 1, so x = W(1), the omega constant
        "roots": [0.5671432904097838],
    },
    "P3": {
        "title": r"$f(x) = (x - 1)^3$",
        "f": lambda x: (x - 1)**3,
        "df": lambda x: 3 * (x - 1)**2,
        "g": lambda x: x - (x - 1)**3,
        "a": 0.0, "b": 2.5, "x0": 2.5,
        "roots": [1],  # triple root
    },
    "P4": {
        "title": r"$f(x) = \arctan(x - 1)$",
        "f": lambda x: atan(x - 1),
        "df": lambda x: 1 / (1 + (x - 1)**2),
        "g": lambda x: x - atan(x - 1),
        "a": -3.0, "b": 7.0, "x0": 3.0,
        "roots": [1],
    },
}


# ---------------------------------------------------------------------------
# 2. Bookkeeping shared by all methods
# ---------------------------------------------------------------------------

class Run:
    """Stores the progress of one run and applies the stopping rules."""

    def __init__(self, f):
        self.f = f
        self.iterations = 0
        self.x = None         # latest approximation (None = not available)
        self.step = None      # latest |x_n - x_(n-1)|
        self.residual = None  # |f(x_n)|
        self.status = None    # None while the method is still running
        self.history = []     # (n, x_n, step) for iterations.csv and the plots

    def accept_start(self, x):
        """Accept a bracket endpoint that is already an exact root."""
        self.x, self.residual, self.status = x, 0.0, "converged"

    def update(self, x, previous):
        """Record a new approximation x and return f(x).

        `previous` is the approximation before x, or None if there is no step
        yet (first trial point of a bracketing method). When a stopping rule
        applies, self.status is set and the calling loop ends.
        """
        self.iterations += 1

        if not cmath.isfinite(x):
            self.x = self.step = self.residual = None
            self.status = "diverged"
            return None

        self.x = x
        self.step = None if previous is None else abs(x - previous)
        self.residual = None  # stays unavailable if f(x) raises an error
        self.history.append((self.iterations, x, self.step))

        fx = self.f(x)
        self.residual = abs(fx)

        if abs(x) > HUGE or not cmath.isfinite(fx):
            self.status = "diverged"
        elif fx == 0 or (self.step is not None and self.step < TOL):
            self.status = "converged"
        elif self.iterations >= MAX_ITER:
            self.status = "max_iter"
        return fx


def solve(method, f, *args):
    """Run one method and turn arithmetic errors into a status."""
    run = Run(f)
    try:
        method(run, f, *args)
    except ZeroDivisionError:
        run.status = "failed"
    except ValueError:            # f is undefined there, e.g. atan(i)
        run.status = "failed"
    except OverflowError:         # the value is too large for a float
        run.status = "diverged"
    return run


# ---------------------------------------------------------------------------
# 3. The six methods
# ---------------------------------------------------------------------------

def bracketing(run, f, a, b, next_point):
    """Common loop of Bisection and False Position.

    The two methods differ only in next_point(a, b, fa, fb), the formula for
    the trial point inside the bracket.
    """
    fa, fb = f(a), f(b)
    if fa == 0:
        return run.accept_start(a)
    if fb == 0:
        return run.accept_start(b)
    if fa * fb > 0:
        run.status = "no_bracket"
        return

    previous = None  # the first trial point has nothing to be compared with
    while run.status is None:
        c = next_point(a, b, fa, fb)
        fc = run.update(c, previous)
        if run.status is not None:
            return
        # Keep the half in which f changes sign.
        if (fa > 0) == (fc > 0):
            a, fa = c, fc
        else:
            b, fb = c, fc
        previous = c


def bisection(run, f, a, b):
    """x = midpoint of the bracket."""
    bracketing(run, f, a, b, lambda a, b, fa, fb: (a + b) / 2)


def false_position(run, f, a, b):
    """x = where the chord through (a, f(a)) and (b, f(b)) crosses zero."""
    bracketing(run, f, a, b,
               lambda a, b, fa, fb: (a * fb - b * fa) / (fb - fa))


def fixed_point(run, f, g, x):
    """x_(n+1) = g(x_n)"""
    while run.status is None:
        x_new = g(x)
        run.update(x_new, x)
        x = x_new


def newton(run, f, df, x):
    """x_(n+1) = x_n - f(x_n) / f'(x_n)"""
    fx = f(x)
    while run.status is None:
        x_new = x - fx / df(x)
        fx = run.update(x_new, x)
        x = x_new


def secant(run, f, x_prev, x):
    """Newton's formula with f' replaced by the slope through two points."""
    f_prev, fx = f(x_prev), f(x)
    while run.status is None:
        x_new = x - fx * (x - x_prev) / (fx - f_prev)
        f_new = run.update(x_new, x)
        x_prev, f_prev = x, fx
        x, fx = x_new, f_new


def muller(run, f, x0, x1, x2):
    """Fit a parabola through three points and take its root nearest to x2.

    With t = x - x2 the parabola is A t^2 + B t + C, where C = f(x2). Its
    nearest root is t = -2C / (B +- sqrt(B^2 - 4AC)), using the sign that
    makes the denominator larger in absolute value. The square root can be
    complex, so the whole method works in complex arithmetic.
    """
    x0, x1, x2 = complex(x0), complex(x1), complex(x2)
    f0, f1, f2 = f(x0), f(x1), f(x2)
    while run.status is None:
        h1, h2 = x1 - x0, x2 - x1
        d1, d2 = (f1 - f0) / h1, (f2 - f1) / h2   # divided differences
        A = (d2 - d1) / (h1 + h2)
        B = d2 + A * h2
        C = f2
        # Adding 0j turns an imaginary part of -0.0 into +0.0, so sqrt always
        # returns the principal root (+i*s) of a negative real number.
        root = cmath.sqrt(B * B - 4 * A * C + 0j)
        plus, minus = B + root, B - root
        denominator = plus if abs(plus) >= abs(minus) else minus

        x3 = x2 - 2 * C / denominator
        f3 = run.update(x3, x2)
        x0, x1, x2 = x1, x2, x3
        f0, f1, f2 = f1, f2, f3


# ---------------------------------------------------------------------------
# 4. All 25 runs
# ---------------------------------------------------------------------------

def run_all():
    """Return a list of (problem, method, Run) in the order of the CSV."""
    results = []
    for name, p in PROBLEMS.items():
        f, a, b, x0 = p["f"], p["a"], p["b"], p["x0"]
        results += [
            (name, "Bisection", solve(bisection, f, a, b)),
            (name, "False Position", solve(false_position, f, a, b)),
            (name, "Fixed-Point", solve(fixed_point, f, p["g"], x0)),
            (name, "Secant", solve(secant, f, a, b)),
            (name, "Newton-Raphson", solve(newton, f, p["df"], x0)),
            (name, "Muller", solve(muller, f, a, (a + b) / 2, b)),
        ]
        if name == "P1":
            results.append(("P1_extra", "Muller", solve(muller, f, 2, 3, 4)))
    return results


# ---------------------------------------------------------------------------
# 5. CSV output
# ---------------------------------------------------------------------------

def format_x(x):
    """Approximation with 12 significant digits, or "-" if unavailable.

    Parts of a complex number that are zero to 12 decimals are rounding noise
    and are dropped, so 1+0j prints as 1.
    """
    if x is None:
        return "-"
    if isinstance(x, complex):
        re, im = round(x.real, 12), round(x.imag, 12)
        if im != 0:
            return f"{re:.12g}{im:+.12g}j"
        x = x.real
    return f"{x:.12g}"


def format_small(value):
    """Step or residual in scientific notation, or "-" if unavailable."""
    return "-" if value is None else f"{value:.6e}"


def write_csv(results, path):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["problem", "method", "approximation", "iterations",
                         "final_step", "residual", "status"])
        for problem, method, run in results:
            writer.writerow([problem, method, format_x(run.x), run.iterations,
                             format_small(run.step),
                             format_small(run.residual), run.status])


def write_iterations(results, path):
    """Write every x_n with 15 significant digits, imaginary parts included."""
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["problem", "method", "n", "x_n", "step"])
        for problem, method, run in results:
            for n, x, step in run.history:
                writer.writerow([problem, method, n, f"{x:.15g}",
                                 format_small(step)])


# ---------------------------------------------------------------------------
# 6. Plots
# ---------------------------------------------------------------------------

# Each method keeps the same colour and marker in all four figures.
STYLES = {
    "Bisection":      ("#257de0", "o"),
    "False Position": ("#f47230", "s"),
    "Fixed-Point":    ("#00b894", "^"),
    "Secant":         ("#f2a600", "D"),
    "Newton-Raphson": ("#ee7fac", "v"),
    "Muller":         ("#008a17", "P"),
}


def plot_problem(problem, results, path):
    """Step size |x_n - x_(n-1)| against n on a logarithmic y-axis."""
    plt.figure(figsize=(6.6, 4.1))
    for name, method, run in results:
        if name != problem:
            continue
        # log(0) is undefined, so zero steps are left out. The first trial of
        # a bracketing method has no step (None) and is left out too.
        points = [(n, step) for n, x, step in run.history if step]
        if not points:
            continue
        color, marker = STYLES[method]
        label = method
        if run.status != "converged":
            label += f" ({run.status})"
        # On long runs draw only some of the markers, but always the last one.
        last = len(points) - 1
        marked = sorted({*range(0, last, max(1, len(points) // 25)), last})
        plt.plot(*zip(*points), color=color, marker=marker, label=label,
                 linewidth=2, markersize=7, markeredgecolor="white",
                 markeredgewidth=0.8, markevery=marked)

    plt.yscale("log")
    plt.axhline(TOL, color="#666666", linestyle="--", linewidth=1.2,
                label=r"tolerance $10^{-9}$")
    plt.title(f"{problem}: {PROBLEMS[problem]['title']}")
    plt.xlabel("Iteration number $n$")
    plt.ylabel(r"Step size $|x_n - x_{n-1}|$")
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.gca().set_axisbelow(True)
    plt.grid(True, color="#e3e3e3", linewidth=0.8)
    plt.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# 7. Comparison with the exact roots
# ---------------------------------------------------------------------------

def print_verification(results):
    """Print the distance from each result to the nearest exact root."""
    print(f"{'problem':<9} {'method':<15} {'nearest exact root':<20} "
          f"{'|error|':<10} status")
    for problem, method, run in results:
        roots = PROBLEMS[problem.removesuffix("_extra")]["roots"]
        if run.x is None or run.status == "diverged":
            exact, error = "-", "-"
        else:
            nearest = min(roots, key=lambda r: abs(run.x - r))
            exact, error = format_x(nearest), f"{abs(run.x - nearest):.2e}"
        print(f"{problem:<9} {method:<15} {exact:<20} {error:<10} "
              f"{run.status}")


def main():
    results = run_all()

    csv_path = OUT_DIR / "results.csv"
    write_csv(results, csv_path)
    write_iterations(results, OUT_DIR / "iterations.csv")
    for problem in PROBLEMS:
        plot_problem(problem, results, OUT_DIR / f"{problem.lower()}.png")

    print("results.csv")
    print(csv_path.read_text(encoding="utf-8"))
    print("Comparison with the exact roots")
    print_verification(results)


if __name__ == "__main__":
    main()
