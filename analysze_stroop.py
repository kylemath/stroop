#!/usr/bin/env python3
"""Week 7 Part 2: reanalyse the Stroop data from Hedge, Powell & Sumner (2018).

Hedge, C., Powell, G., & Sumner, P. (2018). The reliability paradox: Why robust
cognitive tasks do not produce reliable individual differences. Behavior
Research Methods, 50(3), 1166-1186. https://doi.org/10.3758/s13428-017-0935-1
Data: https://osf.io/cwzds/ (tidied into one CSV on the course site).

Run from week07-methods/ (the Week 4 virtual environment works; matplotlib is
only needed for the figures):

    python3 analyze_stroop.py
    python3 analyze_stroop.py --mine stroop-week07.csv
    python3 analyze_stroop.py --mine stroop-week07.csv --rule course

The first run downloads hedge2018-stroop.csv into this folder.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import urllib.request
from collections import defaultdict
from pathlib import Path

DATA_URL = "https://kylemath.github.io/Psych302-305-KyleMathewson/data/hedge2018-stroop.csv"
LOCAL = Path("hedge2018-stroop.csv")
MIN_ACCURACY = 0.60


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stroop effect and test-retest reliability, Hedge et al. (2018).")
    parser.add_argument("--hedge", type=Path, default=LOCAL, help="Path to hedge2018-stroop.csv")
    parser.add_argument("--mine", type=Path, help="Your own Stroop CSV (columns: condition, rt, correct)")
    parser.add_argument(
        "--rule",
        choices=["hedge", "course"],
        default="hedge",
        help="hedge: drop RT < 100 ms and RT more than 3 MADs from the median; course: keep 150-2500 ms",
    )
    parser.add_argument("--out", type=Path, default=Path("output"), help="Folder for numbers.md and figures")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [{k.strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(handle)]


def fetch_hedge(path: Path) -> None:
    if path.exists():
        return
    print(f"Downloading {DATA_URL} ...")
    urllib.request.urlretrieve(DATA_URL, path)


def keep_rts(rts: list[float], rule: str) -> list[float]:
    """Apply the trimming rule to one person's correct RTs in one condition."""
    if rule == "course":
        return [rt for rt in rts if 150 <= rt <= 2500]
    rts = [rt for rt in rts if rt >= 100]
    if len(rts) < 3:
        return rts
    med = statistics.median(rts)
    mad = statistics.median(abs(rt - med) for rt in rts)
    # The paper says "three times each individual's median absolute deviation".
    # Here that is read as: per person, per session, per condition. Is that what they did?
    return [rt for rt in rts if abs(rt - med) <= 3 * mad]


QUARTILE_LABELS = ("Q1 fastest", "Q2", "Q3", "Q4 slowest")


def quartile_bounds(n: int) -> list[tuple[int, int]]:
    """Split n sorted trials into four contiguous quartiles, fastest first.

    Remainder trials go to the faster quartiles, so the first group has ceil(n/4) trials.
    """
    sizes = [n // 4] * 4
    for i in range(n % 4):
        sizes[i] += 1
    bounds = []
    start = 0
    for size in sizes:
        bounds.append((start, start + size))
        start += size
    return bounds


def quartile_groups(rts: list[float]) -> list[list[float]]:
    """Four lists of RTs, fastest quartile first. Empty when that quartile has no trials."""
    ordered = sorted(rts)
    return [ordered[start:stop] for start, stop in quartile_bounds(len(ordered))]


def fastest_quartile(rts: list[float]) -> float | None:
    """Mean of the fastest quarter of RTs (at least one trial)."""
    if not rts:
        return None
    group = quartile_groups(rts)[0]
    return statistics.mean(group) if group else None


def person_means(rows: list[dict[str, str]], rule: str) -> dict:
    """Return {(study, participant, session): {"accuracy": a, "congruent": m, "incongruent": m}}.

    Congruent and incongruent values are fastest-quartile RTs. Each condition also stores
    `_q` (mean RT of all four quartiles) and `_trials` (the trials in each quartile).
    """
    rts = defaultdict(list)
    hits = defaultdict(int)
    counts = defaultdict(int)
    for row in rows:
        if row["condition"] not in ("congruent", "incongruent", "neutral"):
            continue
        key = (row["study"], row["participant"], row["session"])
        counts[key] += 1
        if row["correct"] == "1":
            hits[key] += 1
            rts[key + (row["condition"],)].append(float(row["rt_ms"]))
    out = {}
    for key, n in counts.items():
        cell = {"accuracy": hits[key] / n}
        for condition in ("congruent", "incongruent"):
            kept = keep_rts(rts.get(key + (condition,), []), rule)
            groups = quartile_groups(kept)
            cell[condition] = statistics.mean(groups[0]) if groups[0] else None
            cell[f"{condition}_q"] = [statistics.mean(group) if group else None for group in groups]
            cell[f"{condition}_trials"] = groups
        out[key] = cell
    return out


def pearson(xs: list[float], ys: list[float]) -> float:
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / (sxx * syy) ** 0.5


def my_effect(path: Path, rule: str) -> tuple[float, float, int]:
    rows = read_csv(path)
    rt_col = "rt" if "rt" in rows[0] else "rt_ms"
    rows = [r for r in rows if r.get("practice", "0") != "1"]
    means = {}
    n = 0
    for condition in ("congruent", "incongruent"):
        rts = [float(r[rt_col]) for r in rows if r["condition"] == condition and r.get("correct", "1") == "1"]
        kept = keep_rts(rts, rule)
        if not kept:
            raise SystemExit(f"No usable {condition} trials in {path}. Check the condition and correct columns.")
        means[condition] = fastest_quartile(kept)
        n += len(kept)
    return means["congruent"], means["incongruent"], n


CONDITION_COLOR = {"congruent": "#6f8f72", "incongruent": "#c4a574"}
QUARTILE_COLORS = ("#2f4f3e", "#6f8f72", "#c4a574", "#eadcc4")


def bin_edges(values: list[float], n: int = 15) -> list[float]:
    lo, hi = min(values), max(values)
    pad = (hi - lo) * 0.02 or 1.0
    lo, hi = lo - pad, hi + pad
    step = (hi - lo) / n
    return [lo + i * step for i in range(n + 1)]


def draw_condition_block(axes, by_condition: dict[str, tuple[list[float], list[float]]], quartile_label: str) -> None:
    """Histogram and session-to-session scatter for congruent and incongruent."""
    names = ("congruent", "incongruent")
    session1 = [rt for name in names for rt in by_condition[name][0]]
    both = [rt for name in names for rt in by_condition[name][0] + by_condition[name][1]]
    edges = bin_edges(session1)
    span = max(both) - min(both) or 1.0
    axis_lo, axis_hi = min(both) - 0.05 * span, max(both) + 0.05 * span
    for row, name in enumerate(names):
        s1, s2 = by_condition[name]
        color = CONDITION_COLOR[name]
        hist_ax, scatter_ax = axes[row]
        hist_ax.hist(s1, bins=edges, color=color, edgecolor="#1c1915", linewidth=0.4)
        hist_ax.set_xlabel(f"{name.capitalize()} session 1 (ms)", fontsize=8)
        hist_ax.set_ylabel("Participants", fontsize=8)
        hist_ax.tick_params(labelsize=7)
        scatter_ax.scatter(s1, s2, s=12, color=color, edgecolor="#1c1915", linewidths=0.3)
        scatter_ax.plot([axis_lo, axis_hi], [axis_lo, axis_hi], color="#1c1915", linewidth=0.8, linestyle=":")
        scatter_ax.set_xlim(axis_lo, axis_hi)
        scatter_ax.set_ylim(axis_lo, axis_hi)
        scatter_ax.set_xlabel("Session 1 (ms)", fontsize=8)
        scatter_ax.set_ylabel("Session 2 (ms)", fontsize=8)
        scatter_ax.tick_params(labelsize=7)
        if row == 0:
            hist_ax.set_title(quartile_label, fontsize=11, loc="left")
        scatter_ax.set_title(f"{name.capitalize()}  r = {pearson(s1, s2):.2f}", fontsize=10)


def draw_figures(
    out: Path,
    effects_s1: list[float],
    pairs: list[tuple[float, float]],
    mine: float | None,
    by_quartile: list[dict[str, tuple[list[float], list[float]]]],
    trial_rts: dict[str, list[list[float]]],
) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is missing, so no figures. pip install matplotlib")
        return []
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.hist(effects_s1, bins=20, color="#c4a574", edgecolor="#1c1915")
    if mine is not None:
        ax.axvline(mine, color="#1c1915", linestyle="--", linewidth=1.4, label=f"me = {mine:.0f} ms")
        ax.legend(frameon=False)
    ax.set_xlabel("Stroop effect, session 1 (fastest-quartile RT, ms)")
    ax.set_ylabel("Participants")
    fig.tight_layout()
    fig.savefig(out / "effects.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.scatter([a for a, _ in pairs], [b for _, b in pairs], color="#c4a574", edgecolor="#1c1915")
    lo = min(min(p) for p in pairs)
    hi = max(max(p) for p in pairs)
    ax.plot([lo, hi], [lo, hi], color="#1c1915", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Stroop effect, session 1 (fastest-quartile RT, ms)")
    ax.set_ylabel("Stroop effect, session 2 (fastest-quartile RT, ms)")
    fig.tight_layout()
    fig.savefig(out / "retest.png", dpi=150)
    plt.close(fig)

    fig = plt.figure(figsize=(9.2, 28))
    outer = fig.add_gridspec(5, 1, height_ratios=[1, 1, 1, 1, 1.35], hspace=0.34, left=0.08, right=0.98, top=0.975, bottom=0.04)
    for q, label in enumerate(QUARTILE_LABELS):
        inner = outer[q].subgridspec(2, 2, hspace=0.55, wspace=0.28)
        axes = [[fig.add_subplot(inner[row, col]) for col in range(2)] for row in range(2)]
        draw_condition_block(axes, by_quartile[q], label)

    pooled = [rt for condition in ("congruent", "incongruent") for group in trial_rts[condition] for rt in group]
    edges = bin_edges(pooled, n=40)
    bottom = outer[4].subgridspec(1, 2, wspace=0.18)
    source_axes = []
    for col, condition in enumerate(("congruent", "incongruent")):
        ax = fig.add_subplot(bottom[0, col], sharey=source_axes[0] if source_axes else None)
        source_axes.append(ax)
        ax.hist(
            trial_rts[condition],
            bins=edges,
            stacked=True,
            color=QUARTILE_COLORS,
            edgecolor="#1c1915",
            linewidth=0.2,
            label=QUARTILE_LABELS,
        )
        ax.set_title(condition.capitalize(), fontsize=12)
        ax.set_xlabel("Reaction time of every kept correct trial (ms)", fontsize=9)
        ax.tick_params(labelsize=8)
    source_axes[0].set_ylabel("Trials", fontsize=10)
    source_axes[1].legend(frameon=False, ncol=2, fontsize=8, loc="upper right")
    fig.savefig(out / "conditions.png", dpi=140)
    plt.close(fig)

    panels = []
    for q, label in enumerate(QUARTILE_LABELS):
        for condition in ("congruent", "incongruent"):
            panels.append((f"{label}  {condition}", by_quartile[q][condition][0], CONDITION_COLOR[condition]))
    all_scores = [rt for _, scores, _ in panels for rt in scores]
    edges = bin_edges(all_scores, n=40)
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(8.2, 14), sharex=True, sharey=True, gridspec_kw={"hspace": 0.38}
    )
    for ax, (label, scores, color) in zip(axes, panels):
        ax.hist(scores, bins=edges, color=color, edgecolor="#1c1915", linewidth=0.3)
        mean_rt = statistics.mean(scores)
        ax.axvline(mean_rt, color="#1c1915", linestyle="--", linewidth=1.1)
        ax.annotate(
            f"{mean_rt:.0f} ms",
            xy=(mean_rt, 0.92),
            xycoords=("data", "axes fraction"),
            xytext=(5, 0),
            textcoords="offset points",
            va="top",
            fontsize=8,
        )
        ax.set_ylabel("Participants", fontsize=8)
        ax.set_title(label, loc="left", fontsize=10)
        ax.tick_params(labelsize=8)
    axes[-1].set_xlabel("Session 1 quartile reaction time (ms)")
    fig.savefig(out / "histograms.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return ["effects.png", "retest.png", "conditions.png", "histograms.png"]


def main() -> None:
    args = parse_args()
    fetch_hedge(args.hedge)
    cells = person_means(read_csv(args.hedge), args.rule)

    people = {(s, p) for s, p, _ in cells}
    kept_people = sorted(
        (s, p)
        for s, p in people
        if all(
            (s, p, sess) in cells
            and cells[(s, p, sess)]["accuracy"] >= MIN_ACCURACY
            and None not in (cells[(s, p, sess)]["congruent"], cells[(s, p, sess)]["incongruent"])
            and all(
                value is not None
                for condition in ("congruent", "incongruent")
                for value in cells[(s, p, sess)][f"{condition}_q"]
            )
            for sess in ("1", "2")
        )
    )
    dropped = len(people) - len(kept_people)

    lines = [f"Rule: `{args.rule}`. Participants: {len(kept_people)} kept, {dropped} excluded "
             f"(missing a session or accuracy under {MIN_ACCURACY:.0%}).",
             "Each person's RT is the mean of the fastest quartile of their kept correct trials.",
             ""]
    lines.append("| Session | Congruent fastest quartile (ms) | Incongruent fastest quartile (ms) | Stroop effect (ms) | Effect > 0 |")
    lines.append("| --- | --- | --- | --- | --- |")
    effects = {}
    by_condition = {}
    for condition in ("congruent", "incongruent"):
        by_condition[condition] = tuple(
            [cells[(s, p, sess)][condition] for s, p in kept_people] for sess in ("1", "2")
        )
    for sess_i, sess in enumerate(("1", "2")):
        con = by_condition["congruent"][sess_i]
        inc = by_condition["incongruent"][sess_i]
        effects[sess] = [i - c for c, i in zip(con, inc)]
        positive = sum(1 for e in effects[sess] if e > 0)
        lines.append(
            f"| {sess} | {statistics.mean(con):.0f} | {statistics.mean(inc):.0f} | "
            f"{statistics.mean(effects[sess]):.0f} (SD {statistics.stdev(effects[sess]):.0f}) | "
            f"{positive} of {len(kept_people)} |"
        )
    by_quartile = []
    trial_rts = {condition: [[] for _ in QUARTILE_LABELS] for condition in ("congruent", "incongruent")}
    for q in range(len(QUARTILE_LABELS)):
        block = {}
        for condition in ("congruent", "incongruent"):
            block[condition] = tuple(
                [cells[(s, p, sess)][f"{condition}_q"][q] for s, p in kept_people] for sess in ("1", "2")
            )
        by_quartile.append(block)
    for s, p in kept_people:
        for sess in ("1", "2"):
            for condition in ("congruent", "incongruent"):
                for q, group in enumerate(cells[(s, p, sess)][f"{condition}_trials"]):
                    trial_rts[condition][q].extend(group)

    r_effect = pearson(effects["1"], effects["2"])
    r_con = pearson(*by_condition["congruent"])
    r_inc = pearson(*by_condition["incongruent"])
    lines += [
        "",
        "Session 1 vs session 2, same people three weeks apart (Pearson r):",
        f"- Congruent fastest-quartile RT: r = {r_con:.2f}",
        f"- Incongruent fastest-quartile RT: r = {r_inc:.2f}",
        f"- Stroop effect: r = {r_effect:.2f}",
        "",
        "The paper reports ICCs, not Pearson r, so expect close but not identical numbers.",
        "",
        "Test-retest r within each quartile (fastest to slowest):",
        "",
        "| Quartile | Congruent r | Incongruent r |",
        "| --- | --- | --- |",
    ]
    for q, label in enumerate(QUARTILE_LABELS):
        lines.append(
            f"| {label} | {pearson(*by_quartile[q]['congruent']):.2f} | "
            f"{pearson(*by_quartile[q]['incongruent']):.2f} |"
        )
    lines.append("")
    lines.append("Each person's trials are split within condition and session. The bottom of `conditions.png` is every kept correct trial, stacked by that split.")

    mine = None
    # Own dataset (--mine) analysis commented out.
    # if args.mine:
    #     con, inc, n = my_effect(args.mine, args.rule)
    #     mine = inc - con
    #     below = sum(1 for e in effects["1"] if e < mine)
    #     lines += [
    #         "",
    #         f"Me (`{args.mine.name}`, {n} usable correct trials): congruent {con:.0f} ms, "
    #         f"incongruent {inc:.0f} ms, Stroop effect {mine:.0f} ms. "
    #         f"That is larger than {below} of {len(effects['1'])} Hedge participants in session 1.",
    #     ]

    figures = draw_figures(
        args.out,
        effects["1"],
        list(zip(effects["1"], effects["2"])),
        mine,
        by_quartile,
        trial_rts,
    )
    if figures:
        lines += ["", "Figures: " + ", ".join(f"`output/{name}`" for name in figures)]

    text = "\n".join(lines) + "\n"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "numbers.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {args.out / 'numbers.md'}")


if __name__ == "__main__":
    main()