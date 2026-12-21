"""Draws the diagrams for the report and slides from ../iterations.csv."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA, PINK = "#257de0", "#d9541a", "#008f73", "#d1477f"
GREY, INK = "#777777", "#191919"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})

# iterates[(problem, method)] = [x_1, x_2, ...];  steps likewise
iterates, steps = {}, {}
with open(HERE.parent / "iterations.csv", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        key = row["problem"], row["method"]
        iterates.setdefault(key, []).append(complex(row["x_n"]).real)
        if row["step"] != "-" and float(row["step"]) > 0:
            steps.setdefault(key, []).append((int(row["n"]), float(row["step"])))


def cobweb(ax, updates=6):
    """Fixed-point iteration on P2: up to y = g(x), across to y = x."""
    t = np.linspace(0.48, 0.63, 200)
    ax.plot(t, np.exp(-t), color=BLUE, lw=2)
    ax.plot(t, t, color=GREY, lw=1.5)
    xs = [0.5] + iterates["P2", "Fixed-Point"][:updates]
    px, py = [xs[0]], [0.48]
    for old, new in zip(xs, xs[1:]):
        px += [old, new]
        py += [new, new]
    ax.plot(px, py, color=ORANGE, lw=1.5)
    ax.annotate("$y=g(x)=e^{-x}$", (0.482, 0.6245), color=INK)
    ax.annotate("$y=x$", (0.612, 0.598), color=INK)
    for k, dx in ((0, 0.002), (1, 0.002), (2, 0.002)):
        ax.plot([xs[k]] * 2, [0.48, xs[k + 1]], color=GREY, lw=0.8, ls=":")
        ax.annotate(f"$x_{k}$", (xs[k] + dx, 0.483), color=INK)
    ax.set(xlim=(0.48, 0.63), ylim=(0.48, 0.635), xlabel="$x$", ylabel="$y$",
           title="Fixed-point on P2: cobweb")


def tangents(ax, f, df, xs, span, ylim, labels, title):
    """Newton's method: follow each tangent down to the x-axis."""
    t = np.linspace(*span, 400)
    ax.axhline(0, color=GREY, lw=1)
    ax.plot(t, f(t), color=BLUE, lw=2)
    for k, (old, new) in enumerate(zip(xs, xs[1:])):
        ax.plot([old, old], [0, f(old)], color=GREY, lw=0.8, ls=":")
        ax.plot([old, new], [f(old), 0], color=ORANGE, lw=1.5)
        ax.plot(old, f(old), "o", color=ORANGE, ms=6)
    for k, x in enumerate(xs):
        ax.plot(x, 0, "o", color=INK, ms=4)
        ax.annotate(f"$x_{k}$", (x, 0), xytext=labels[k],
                    textcoords="offset points", ha="center", color=INK)
    ax.set(xlim=span, ylim=ylim, xlabel="$x$", ylabel="$f(x)$", title=title)


def newton_p3(ax):
    tangents(ax, lambda x: (x - 1)**3, lambda x: 3 * (x - 1)**2,
             [2.5] + iterates["P3", "Newton-Raphson"][:3], (0.8, 2.6),
             (-0.6, 3.6), [(0, -15)] * 4, "Newton on P3: tangent lines")


# Report, section 5: how each method works
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1))
cobweb(axes[0])
newton_p3(axes[1])
fig.tight_layout()
fig.savefig(HERE / "methods.png", dpi=200)

# Report, P4: Newton's first two updates
fig, ax = plt.subplots(figsize=(7.4, 2.5))
tangents(ax, lambda x: np.arctan(x - 1), lambda x: 1 / (1 + (x - 1)**2),
         [3.0] + iterates["P4", "Newton-Raphson"][:2], (-5, 17), (-1.7, 1.9),
         [(0, -15), (-2, 7), (0, 7)],
         "Newton on P4: each tangent is flatter, so each step is longer")
ax.annotate("slope 0.2", (0.0, 0.62), ha="right", color=INK)
ax.annotate("slope 0.0741", (7.2, -0.85), color=INK)
fig.tight_layout()
fig.savefig(HERE / "newton_p4.png", dpi=200)

# Slides: diagrams and results
plt.rcParams.update({"font.size": 15})
for name, draw in (("slide_cobweb", cobweb), ("slide_tangents", newton_p3)):
    fig, ax = plt.subplots(figsize=(5.8, 3.7))
    draw(ax)
    ax.set_title("")
    fig.tight_layout()
    fig.savefig(HERE.parent / "slides" / f"{name}.png", dpi=200)

fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
for ax, problem, title in zip(axes, ("P2", "P3"),
                              ("P2: simple root", "P3: triple root")):
    for method, color, marker in (("Fixed-Point", AQUA, "^"),
                                  ("Newton-Raphson", PINK, "v")):
        n, s = zip(*steps[problem, method])
        ax.plot(n, s, color=color, marker=marker, lw=2, ms=7, label=method)
    ax.axhline(1e-9, color=GREY, ls="--", lw=1.3, label="tolerance $10^{-9}$")
    ax.set_yscale("log")
    ax.grid(color="#e3e3e3")
    ax.set_axisbelow(True)
    ax.set(xlabel="Iteration number $n$", ylabel="Step $|x_n-x_{n-1}|$",
           title=title)
    ax.legend(fontsize=13)
fig.tight_layout()
fig.savefig(HERE.parent / "slides" / "slide_results.png", dpi=200)
