#!/usr/bin/env python3
"""Recompute the paper's measurement figures from the published raw results (English labels).

Usage: python scripts/make_figures.py results/paper [--out figures]
Writes figures/recomputed/figNN_*.png, numbered as in the manuscript (Figs. 4-10),
and figures/supplement/supp_*.png for the supplementary measurements.
The manuscript's own renderings of Figs. 1-11, including the method illustrations
(Figs. 1-3) and the closed-loop simulation (Fig. 11), are in figures/ and are not
regenerated here. See docs/manuscript_map.md for the full index.
Figs. 7 and 8 also use flashdrive_quality/ and summary_additions.json; see REPRODUCE.md.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from matplotlib import font_manager  # noqa: E402

# Arial as in the manuscript where installed, otherwise matplotlib's bundled DejaVu Sans.
_FONTS = [f for f in ("Arial", "Helvetica", "Liberation Sans")
          if f in {x.name for x in font_manager.fontManager.ttflist}] + ["DejaVu Sans"]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "font.family": "sans-serif", "font.sans-serif": _FONTS})
# Colors of the manuscript figures: public implementation, FlashDrive, RESPECT, and the three cycle stages.
PUB_COLOR, FD_COLOR, RESPECT_COLOR = "#52606D", "#C85A17", "#176C4E"
STAGE_COLORS = {"input_prefill": "#B7C3CC", "decode": "#C0392B", "flow": "#5B7FA6"}


def save(fig, out: Path, name: str, *, tight: bool = True) -> None:
    if tight and not fig.legends:
        fig.tight_layout()
    for ext in ("png",):
        fig.savefig(out / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_fig05_coc_agreement(s, out):
    """Fig. 5: (a) consecutive frame pairs whose CoC repeats the previous one as a whole, is equal from the first token
    and then differs, or differs from the first token; (b) event-window set: frames completed in the initial round
    and their share of Decode time. Vertical stacked columns."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.6, 2.8), gridspec_kw=dict(wspace=0.55))

    def labels_summing_to_100(values):
        # Largest-remainder allocation at 0.1 percentage-point precision.
        # Preserve the raw bar heights; resolve equal remainders in segment order.
        # Thus 313/400 and 87/400 display as 78.3 and 21.7, summing to 100.0.
        scaled = [Decimal(str(value)) * 10 for value in values]
        units = [int(value) for value in scaled]
        order = sorted(range(len(values)), key=lambda i: (-(scaled[i] - units[i]), i))
        for i in order[:1000 - sum(units)]:
            units[i] += 1
        return [f"{value / 10:.1f}" for value in units]

    def cols(ax, rows, colors, names):
        for x, (lab, v) in enumerate(rows):
            bottom = 0
            for h, col, label in zip(v, colors, labels_summing_to_100(v)):
                ax.bar(x, h, bottom=bottom, color=col, width=0.62, edgecolor="white", linewidth=1.0)
                big = h >= 12
                ax.text(x + (0 if big else 0.35), bottom + h / 2, label, ha="center" if big else "left",
                        va="center", fontsize=6 if big else 5.5, color="white" if big else "#5b6770")
                bottom += h
        ax.set(xticks=range(len(rows)), xlim=(-0.55, len(rows) - 0.45), ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
        ax.set_xticklabels([r[0] for r in rows], fontsize=6.5)
        ax.tick_params(axis="x", length=0)
        ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colors], names, loc="lower center",
                  bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=5.8, handlelength=0.9)
    adj = s["adjacent_coc"]
    rows = []
    for k, name in (("event", "Event\nclips"), ("general", "Nominal\ndriving clips")):
        x = adj[k]
        full, none = x["identical"], x["first_token_differs"]
        rows.append((f"{name}\n{x['pairs']:,} pairs",
                     [100 * q / x["pairs"] for q in (full, x["pairs"] - full - none, none)]))
    cols(a, rows, ("#245a8a", "#8fb5d3", "#c5cbd1"),
         ["Full match", "Partial match from the first token", "Differs at the first token"])
    a.tick_params(axis="x", labelsize=5.8)
    a.set_ylabel("Share (%)")
    a.set_title("(a) Match with previous CoC", y=-0.3, fontsize=7)
    c = s["sets"]["event"]["concentration"]
    nf, tt = c["done_frames"] + c["tail_frames"], c["done_ms_sum"] + c["tail_ms_sum"]
    cols(b, [("Frames", [100 * c["done_frames"] / nf, 100 * c["tail_frames"] / nf]),
             ("Decode time", [100 * c["done_ms_sum"] / tt, 100 * c["tail_ms_sum"] / tt])],
         ("#245a8a", "#CBB89D"), ["Complete in initial round", "Tokens remain after initial round"])
    b.set_title("(b) Event-window frames", y=-0.3, fontsize=7)
    save(fig, out, "fig05_coc_agreement")


def draw_supp_n_select(s, out):
    """Supplementary: N selection, including the 1% equivalence band."""
    with plt.rc_context({"font.size": 7.0}):
        rows = s["dev"]["nselect"]
        NS = [r["n"] for r in rows]
        CHOSEN = s["dev"]["chosen"]["N"]
        done = [r["initial_complete_pct"] for r in rows]
        mean, p99, mx = [[r[k] for r in rows] for k in ("mean_ms", "p99_ms", "max_ms")]
        rel = lambda ys: [100 * (y / ys[0] - 1) for y in ys]
        INK, MUTED, GRID, ACC, BAND = "#1E262C", "#5B6770", "#E6E9EC", "#1F5F8B", "#DCE8F2"
        fig, axs = plt.subplots(2, 1, figsize=(3.4, 2.45), sharex=True, gridspec_kw=dict(hspace=0.42, left=0.15, right=0.86, top=0.985, bottom=0.215, height_ratios=[0.8, 1.2]))
        i = NS.index(CHOSEN)
        tie = [n for n, m in zip(NS, mean) if m <= min(mean) * 1.01]
        a = axs[0]
        a.plot(NS, done, '-', color=ACC, lw=1.4, marker='o', ms=3.0, zorder=3)
        a.plot([CHOSEN], [done[i]], 'o', ms=6.4, mfc=ACC, mec='white', mew=1.1, zorder=5)
        a.text(CHOSEN * 1.07, done[i] - 0.6, f'{done[i]:.1f}%', color=ACC, fontsize=6.0, ha='left', va='top')
        a.set_ylabel('Completed (%)', labelpad=3)
        a.set_ylim(80, 91)
        b = axs[1]
        b.axhline(0, color=MUTED, lw=0.6, zorder=1)
        for ys, c, lab in ((rel(mx), '#B8C2CA', 'Max'), (rel(p99), '#B0303A', 'p99'), (rel(mean), ACC, 'Mean')):
            b.plot(NS, ys, '-', color=c, lw=1.4, marker='o', ms=3.0, zorder=3)
            b.plot([CHOSEN], [ys[i]], 'o', ms=6.4, mfc=c, mec='white', mew=1.1, zorder=5)
            xo, yo, ha, va = {'Mean': (1.08, 0.9, 'left', 'bottom'), 'p99': (1.0, 1.0, 'center', 'bottom'), 'Max': (0.93, -1.0, 'right', 'top')}[lab]
            if lab != 'Max':
                b.text(CHOSEN * xo, ys[i] + yo, f'{ys[i]:+.1f}%'.replace('-', '−'), color=c, fontsize=6.0, ha=ha, va=va, zorder=6)
            b.text(NS[-1] * 1.08, ys[-1], lab, color=c if lab != 'Max' else MUTED, va='center', ha='left', fontsize=7)
        b.set_ylabel('Decode time change\nfrom $N=1$ (%)', labelpad=3, linespacing=1.1)
        b.text(1.06, 9.5, '↑ longer', ha='left', va='center', fontsize=6.0, color=MUTED)
        b.text(1.06, -5.7, '↓ shorter', ha='left', va='center', fontsize=6.0, color=MUTED)
        for a_ in axs:
            a_.grid(axis='y', color=GRID, lw=0.5)
            a_.set_axisbelow(True)
            a_.axvspan(min(tie) / 1.12, max(tie) * 1.12, color=BAND, lw=0, zorder=0)
        axs[0].text(0.5, -0.13, '(a) Frames completed in the initial round', transform=axs[0].transAxes, ha='center', va='top', fontsize=7.4, color=INK)
        b.set_xscale('log', base=2)
        b.set_xticks([1, 2, 4, 8, 16, 24], ['1', '2', '4', '8', '16', '24'])
        b.minorticks_off()
        b.set_xlabel('Number of previous frames $N$', labelpad=1, color=MUTED)
        b.text(0.5, -0.37, '(b) Change in Decode time', transform=b.transAxes, ha='center', va='top', fontsize=7.4, color=INK)
        save(fig, out, "supp_n_select", tight=False)


def draw_supp_tile_boundary(s, out, root):
    """Supplementary: median and range across the four measured frames."""
    with plt.rc_context({"font.size": 7.0}):
        from matplotlib.font_manager import FontProperties
        KR = FontProperties(family=plt.rcParams["font.sans-serif"])
        tb = s["dev"]["tile_boundary"]
        raw = json.loads((root / "dev" / "tile_boundary.json").read_text())
        NS = tb["nodes"]
        M = np.array([[r["median_ms"] for r in frame["rows"]] for frame in raw])
        med, lo, hi = np.median(M, 0), M.min(0), M.max(0)
        if not np.allclose(med, tb["median_of_frames_ms"]):
            raise ValueError("tile medians disagree with summary")
        C = '#426685'
        f, ax = plt.subplots(figsize=(3.45, 2.3))
        ax.fill_between(NS, lo, hi, color=C, alpha=0.15, lw=0)
        ax.plot(NS, med, 'o-', color=C, ms=2.6, lw=1)
        for z in (64.5, 128.5):
            ax.axvline(z, color='#aaa', lw=0.7, ls=':')
        for z, lab in ((64.5, '1 → 2 query tiles'), (128.5, '2 → 3')):
            ax.text(z, 121, lab, ha='center', va='bottom', fontsize=6.2, color='#777', fontproperties=KR)
        i64, i65 = (NS.index(64), NS.index(65))
        R = '#C0392B'
        ax.plot([64, 65], [med[i64], med[i65]], ls='none', marker='o', ms=6, mfc='none', mec=R, mew=1.1, zorder=5)
        ax.plot([67.5, 67.5], [med[i64], med[i65]], color=R, lw=1.0)
        for y in (med[i64], med[i65]):
            ax.plot([66.3, 67.5], [y, y], color=R, lw=1.0)
        ax.text(70, (med[i64] + med[i65]) / 2, f'64 → 65 nodes\n+{med[i65] - med[i64]:.1f} ms', ha='left', va='center', fontsize=6.6, color=R, fontproperties=KR, linespacing=1.1)
        ax.set(xticks=[8, 64, 128, 160], ylim=(70, 122))
        ax.set_xlabel('Nodes in the continuation trie', fontproperties=KR, fontsize=7)
        ax.set_ylabel('Median forward time (ms)', fontproperties=KR, fontsize=7)
        ax.grid(alpha=0.12)
        f.tight_layout(pad=0.3)
        save(f, out, "supp_tile_boundary", tight=False)


def draw_fig04_decode_time(s, out):
    """All configurations, one row each, stage groups in a shared centre column: (a) event-window set to the
    left, (b) nominal-driving set to the right, time growing to the right on a log axis. Each row marks the
    mean (circle), p99 and observed maximum (bars) with their values; the shaded columns give target runs
    per frame; the dashed line is #0's observed maximum (values above it in red)."""
    from matplotlib.lines import Line2D
    groups = [("Public implementation and FlashDrive",
               [("#0", "S0", "Public implementation", "#ADB5BD"),
                ("#0′", "FD", "FlashDrive BF16: performance baseline", FD_COLOR)]),
              ("Building the initial trie\nfrom previous CoCs",
               [("#1", "S1", "Initial trie +\nsequential completion", "#2D80B3")]),
              ("Building continuation tries\nfrom draft and retrieved candidates",
               [("#2", "S2b", "#1 + drafting with FD-DFlash", "#8064B1"),
                ("#2′", "S2a", "#1 + retrieving from datastore", "#B9A6D6"),
                ("#3", "S3", "#1 + merged draft and retrieved", "#27907A")]),
              ("Preserving outputs in batched verification\nwith deterministic kernels",
               [("", "K", "Reference Decode", "#6B7780"),
                ("#4", "S4", "#3 + deterministic kernels\n(RESPECT Decode)", "#176C4E")])]
    ink, muted, red = "#1E262C", "#5B6770", "#B0303A"
    bar = {"p99": dict(ms=7.5, mew=1.3), "max": dict(ms=10.5, mew=2.2)}
    rows, heads, y = [], [], 0.0
    for g, members in groups:
        heads.append((g, y)); y += 1.80 if "\n" in g else 1.30   # two-line stage headers need more room
        for m in members:
            rows.append((m, y)); y += 1.15
        y += 0.25
    ymax = y

    def stats(k, code):
        v = s["sets"][k]
        d = v["flashdrive"] if code == "FD" else v["configs"][code]
        L = d["latency_ms"]
        return L["mean"], L["p99"], L["max"], d["target_runs_mean"]

    fig = plt.figure(figsize=(7.6, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.15, 3.6, 2.15], wspace=0.04, left=0.01, right=0.99, top=0.90,
                          bottom=0.14)
    axl, axc, axr = (fig.add_subplot(gs[i]) for i in range(3))
    for ax, k, title in ((axl, "event", "(a) Event-window set (400 frames)"), (axr, "general", "(b) Nominal-driving set (600 frames)")):
        ax.set_xscale("log"); ax.set_xlim(60, 13000); ax.set_ylim(ymax, -0.75)
        for sp in ("top", "left", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_yticks([]); ax.minorticks_off()
        ax.set_xticks([100, 300, 1000, 3000], ["100", "300", "1,000", "3,000"])
        ax.tick_params(axis="x", labelsize=6.5)
        ax.grid(axis="x", color="#EEF0F2", lw=0.6); ax.set_axisbelow(True)
        base = stats(k, "S0")[2]
        ax.axvline(base, color=red, lw=0.8, ls=(0, (4, 2)), zorder=1)
        for _, hy in heads[1:]:
            ax.axhline(hy - 0.42, color="#D5DADE", lw=0.6, zorder=0)
        for (rid, code, _, col), ry in rows:
            mean, p99, vmax, _ = stats(k, code)
            ax.plot([mean, vmax], [ry, ry], color=col, lw=3.0, alpha=0.35, solid_capstyle="round", zorder=2)
            ax.plot(mean, ry, marker="o", ms=5.0, mfc=col, mec="#2A333A", mew=0.6, ls="None", zorder=4)
            for v, nm in ((p99, "p99"), (vmax, "max")):
                ax.plot(v, ry, marker="|", color="#2A333A", ls="None", zorder=5, **bar[nm])
            ax.text(mean * 0.86, ry, f"{mean:,.0f}", ha="right", va="center", fontsize=5.9, color=ink)
            wide = vmax / p99 > 1.35
            ax.text(p99 * (1.0 if wide else 1.02), ry - 0.30, f"{p99:,.0f}", ha="center" if wide else "right",
                    va="bottom", fontsize=5.4, color=muted)
            over = code not in ("S0", "K") and vmax > base
            ax.text(vmax * 1.16, ry, f"{vmax:,.0f}", ha="left", va="center", fontsize=5.9, zorder=6,
                    color=red if over else ink, bbox=dict(fc="white", ec="none", pad=0.4))
            if over:
                ax.text(vmax * 1.16, ry + 0.36, f"(+{100 * (vmax / base - 1):.1f}%)", ha="left", va="center",
                        fontsize=5.2, zorder=6, color=red)
        ax.set_xlabel("Decode time (ms, log)", fontsize=7.0, labelpad=2)
        ax.text(0.5, -0.20, title, transform=ax.transAxes, ha="center", va="top", fontsize=8.2)
    axc.set_xlim(0, 1); axc.set_ylim(ymax, -0.75); axc.axis("off")
    rc, nc = 0.11, 0.5
    runx = (0.0, 1 - rc)
    for x0 in runx:
        axc.axvspan(x0, x0 + rc, color="#F1F3F5", lw=0, zorder=0)
        axc.text(x0 + rc / 2, -0.3, "Passes\nper CoC", ha="center", va="center", fontsize=6.0,
                 fontweight="bold", color=ink, linespacing=1.05)
    for k, (g, hy) in enumerate(heads):
        axc.text(nc, hy + (0.32 if "\n" in g else 0.1), g, ha="center", va="center", fontsize=7.2,
                 fontweight="bold", color=ink, linespacing=1.0)
        if k:
            axc.plot([0.0, 1.0], [hy - 0.42, hy - 0.42], color="#D5DADE", lw=0.6)
    name_kw = dict(fontsize=6.4, color=ink, ha="left", va="center", linespacing=1.0)
    fig.canvas.draw()
    inv = axc.transData.inverted()

    def edges(t):
        (x0, _), (x1, _) = inv.transform(t.get_window_extent())
        return x0, x1

    arts = []
    for (rid, code, name, col), ry in rows:
        for x0, k in zip(runx, ("event", "general")):
            axc.text(x0 + rc / 2, ry, f"{stats(k, code)[3]:.2f}", ha="center", va="center", fontsize=6.8, color=ink)
        mk, = axc.plot(0.0, ry, marker="s", ms=5.5, color=col, ls="None")
        a = [axc.text(0.025, ry, rid, ha="left", va="center", fontsize=7.0, color=ink, fontweight="bold")]
        a.append(axc.text(0.025 if not rid else 0.10, ry, name, **name_kw))
        arts.append((mk, a))
    fig.canvas.draw()
    right = max(edges(t)[1] for _, a in arts for t in a)
    shift = nc - (-0.012 + right) / 2
    for mk, a in arts:
        mk.set_xdata([mk.get_xdata()[0] + shift])
        for t in a:
            t.set_x(t.get_position()[0] + shift)
    hs = [Line2D([], [], color="#2A333A", marker="o", mfc="white", ls="None", ms=5, label="Mean")]
    hs += [Line2D([], [], color="#2A333A", marker="|", ls="None", label=n, **bar[k])
           for k, n in (("p99", "p99"), ("max", "Observed max"))]
    hs.append(Line2D([], [], color=red, lw=0.8, ls=(0, (4, 2)), label="Observed max of #0"))
    fig.legend(handles=hs, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), columnspacing=1.4,
               handlelength=1.4, fontsize=6.9)
    for ext in ("png",):
        fig.savefig(out / f"fig04_decode_time.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def draw_fig06_sources_event_timeline(s, root, out):
    """Fig. 6: (a)-(b) continuation candidate sources on frames that need continuation rounds (J_i > 0), mean and
    observed maximum; (c)-(d) event-window Decode time in five-frame bins labeled by their first frame relative to
    the event start F_E, bin mean and bin maximum. The bin starting at F_E is shaded; arrows give the reduction of
    #4 from #0 in that bin. The oracle takes the faster single-source time per frame after measurement."""
    from matplotlib.lines import Line2D
    rc = {"font.size": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
          "ytick.major.size": 2.2, "hatch.linewidth": 0.6, "axes.labelcolor": "#1E262C", "xtick.color": "#1E262C",
          "ytick.color": "#5B6770"}
    INK, MUTED, GRID, EDGE = "#1E262C", "#5B6770", "#E6E9EC", "#5B6770"
    BARS = [("S1fK", "#4 w/o both sources", "#C9CED3", "//////"), ("S2bK", "#4 w/o datastore", "#8064B1", None),
            ("S2aK", "#4 w/o FD-DFlash", "#B9A6D6", None), ("best", "Per-frame oracle", "white", "//////"),
            ("S4", "#4 (both sources)", RESPECT_COLOR, None)]
    SETS = [("event", "Event window"), ("general", "Nominal driving")]
    vals = {}
    for k, _ in SETS:
        rows = [json.loads(x) for x in (root / "main" / f"frames_{k}.jsonl").read_text().splitlines()]
        t = [r for r in rows if r["configs"]["S1fK"]["fwd"]["tail_tokens"] != 0]
        g = {c: np.array([r["configs"][c]["ms_mean2"] for r in t]) for c in ("S1fK", "S2bK", "S2aK", "S4")}
        g["best"] = np.minimum(g["S2bK"], g["S2aK"])
        vals[k] = {c: (float(v.mean()), float(v.max())) for c, v in g.items()}
    tl = s["sets"]["event"]["event_timeline"]
    bins = [(r["lo"], r["hi"]) for r in tl]
    M = {q: np.array([r[q + "_mean"] for r in tl]) for q in ("seq", "fd", "res")}
    X = {q: np.array([r[q + "_max"] for r in tl]) for q in ("seq", "fd", "res")}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(3.48, 3.10))
        gs = fig.add_gridspec(2, 2, hspace=0.95, wspace=0.30, left=0.13, right=0.99, top=0.885, bottom=0.165)
        ax_a, ax_b, ax_c, ax_d = (fig.add_subplot(gs[i, j]) for i in (0, 1) for j in (0, 1))
        W, G_POS = 0.215, [0.0, 1.32]
        for ax, k, ylim, step, label in ((ax_a, 0, 1900, 500, "(a) Continuation mean ($J_i>0$)"),
                                         (ax_b, 1, 5800, 1000, "(b) Continuation max ($J_i>0$)")):
            gap, sp = ylim * 0.05, ylim * 0.115
            for gi, (key, _) in enumerate(SETS):
                xs = [G_POS[gi] + (bi - 2) * W for bi in range(len(BARS))]
                vs = [vals[key][c][k] for c, *_ in BARS]
                row0 = max(vs) + gap
                for bi, (x, v, (c, _, col, hatch)) in enumerate(zip(xs, vs, BARS)):
                    ax.bar(x, v, width=W * 0.88, color=col, ec=EDGE if hatch else "none",
                           lw=0.55 if hatch else 0, hatch=hatch, zorder=3)
                    ax.annotate(f"{v:,.0f}", xy=(x, v), xytext=(x, row0 + (0, 1, 0, 1, 2)[bi] * sp), ha="center",
                                va="bottom", fontsize=4.9, color=INK if c == "S4" else MUTED,
                                fontweight="bold" if c == "S4" else "normal", zorder=5,
                                arrowprops=dict(arrowstyle="-|>", mutation_scale=3.5, lw=0.45, color=EDGE,
                                                shrinkA=0.6, shrinkB=0.4))
            ax.set_xticks(G_POS, [n for _, n in SETS], fontsize=5.5)
            ax.tick_params(axis="x", length=0, pad=2.0)
            ax.set_xlim(-0.66, 1.98); ax.set_ylim(0, ylim)
            yt = list(range(0, ylim + 1 - (ylim % step), step))
            ax.set_yticks(yt, [f"{v:,}" for v in yt], fontsize=5.5)
            ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
            if k == 0:
                ax.set_ylabel("Decode time (ms)", fontsize=6.2, labelpad=2)
            ax.text(0.5, -0.22, label, transform=ax.transAxes, ha="center", va="top", fontsize=6.2, color=INK)
        fig.legend([plt.Rectangle((0, 0), 1, 1, fc=col, ec=EDGE if hatch else "none", hatch=hatch, lw=0.55)
                    for _, _, col, hatch in BARS], [n for _, n, _, _ in BARS], loc="upper center",
                   bbox_to_anchor=(0.54, 1.00), ncol=3, frameon=False, fontsize=5.6, handlelength=1.1,
                   handleheight=0.75, columnspacing=0.7, handletextpad=0.35)
        C_SEQ, C_FD, C_RES = "#85909B", FD_COLOR, RESPECT_COLOR
        kw = dict(mec="white", mew=0.5)
        xb = np.arange(len(bins))
        sg = lambda z: ("0" if z == 0 else f"{z:+d}").replace("-", "\u2212")
        EV = [lo for lo, _ in bins].index(0)                        # the bin starting at F_E
        for idx, (ax, D, label, ylim, yt) in enumerate(((ax_c, M, "(c) Event-bin mean", (0, 1750), [0, 400, 800, 1200, 1600]),
                                                        (ax_d, X, "(d) Event-bin max", (0, 4650), [0, 1000, 2000, 3000, 4000]))):
            ax.axvspan(EV - 0.5, EV + 0.5, color="#F7E6EB", lw=0, zorder=0)
            ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
            ax.plot(xb, D["seq"], color=C_SEQ, lw=1.3, marker="o", ms=3.0, zorder=3, **kw)
            ax.plot(xb, D["fd"], color=C_FD, lw=1.25, marker="^", ms=3.3, zorder=3, **kw)
            ax.plot(xb, D["res"], color=C_RES, lw=1.6, marker="s", ms=3.0, zorder=4, **kw)
            ax.set_ylim(*ylim)
            ax.set_yticks(yt, [f"{v:,}" for v in yt], fontsize=5.5)
            if idx == 0:
                ax.set_ylabel("Decode time (ms)", fontsize=6.2, labelpad=2)
            ax.set_xlim(-0.45, len(bins) - 0.55)
            ax.set_xticks(xb, [sg(lo) for lo, _ in bins], fontsize=5.2)
            ax.tick_params(axis="x", length=1.8, pad=1.5, colors=MUTED)
            hi, lo = D["seq"][EV], D["res"][EV]                     # #0 and #4 in the shaded bin
            ax.annotate("", (EV, lo), (EV, hi), zorder=6, arrowprops=dict(arrowstyle="<|-|>", color="#7A2E46", lw=0.8,
                                                                         shrinkA=0, shrinkB=0, mutation_scale=5))
            dx = (-0.62, 0.62)[idx]
            ax.text(EV + dx, (800, 4250)[idx], f"{(lo / hi - 1) * 100:.1f}%".replace("-", "\u2212"),
                    ha="right" if dx < 0 else "left", va="center", fontsize=5.4, color="#7A2E46", fontweight="bold",
                    zorder=7)
            ax.text(0.5, -0.45, label, transform=ax.transAxes, ha="center", va="top", fontsize=6.2, color=INK)
        hd = [Line2D([], [], color=C_SEQ, lw=1.3, marker="o", ms=3.0, label="Public impl. (#0)", **kw),
              Line2D([], [], color=C_FD, lw=1.25, marker="^", ms=3.3, label="FlashDrive BF16 (#0\u2032)", **kw),
              Line2D([], [], color=C_RES, lw=1.6, marker="s", ms=3.0, label="RESPECT Decode (#4)", **kw)]
        fig.legend(hd, [h.get_label() for h in hd], loc="lower center", bbox_to_anchor=(0.54, 0.405), ncol=3,
                   frameon=False, fontsize=5.6, handlelength=1.4, columnspacing=0.8, handletextpad=0.35)
        fig.text(0.56, 0.088, "First frame of each five-frame bin relative to the event start $F_E$",
                 ha="center", va="bottom", fontsize=5.8, color=INK)
        fig.savefig(out / "fig06_sources_event_timeline.png", dpi=300)
        plt.close(fig)


def draw_supp_kernel_cost(s, out):
    """Per-call absolute times and changes with deterministic kernels (supplementary kernel cost)."""
    # Layout adapted from the paper figure renderer; values come from public results.
    with plt.rc_context({"font.size": 7.0, "axes.linewidth": 0.6, "xtick.major.size": 0, "ytick.major.width": 0.6, "ytick.major.size": 2.5, "hatch.linewidth": 0.7, "axes.labelcolor": "#1E262C", "xtick.color": "#1E262C", "ytick.color": "#5B6770"}):
        values = {k: v["kernel_percall_ms"] for k, v in s["sets"].items()}
        DEFAULT, DETERMINISTIC, UP, DOWN, INK, MUTED = "#98A3AE", RESPECT_COLOR, "#B43F35", "#1D669A", "#1E262C", "#5B6770"
        OPS = ["Sequential\nstep", "Initial\nround", "Continuation\nround"]
        W = 0.42

        fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.25), sharey=True,
                                 gridspec_kw=dict(wspace=0.1, left=0.13, right=0.99, top=0.84, bottom=0.22))
        for ax, key, tag in zip(axes, ("event", "general"), ("(a) Event window", "(b) Nominal driving")):
            for i, (before, after) in enumerate(values[key][op] for op in ("sequential", "initial", "follow_up")):
                change = 100 * (after / before - 1)
                ax.bar(i - W / 2, before, width=W * 0.95, color=DEFAULT, lw=0, zorder=3)
                ax.bar(i + W / 2, after, width=W * 0.95, color=DETERMINISTIC, lw=0, zorder=3)
                ax.text(i - W / 2, before - 3, f"{before:.1f}", ha="center", va="top", fontsize=5.2, color=INK)
                ax.text(i + W / 2, after - 3, f"{after:.1f}", ha="center", va="top", fontsize=5.2, color="white")
                col = UP if change > 0 else DOWN
                top = max(before, after) + 11
                xb, xa = i - W / 2, i + W / 2
                ax.plot([xb, xb, xa], [before + 2, top, top], color=col, lw=0.8, zorder=4, solid_capstyle="butt")
                ax.annotate("", xy=(xa, after + 1.5), xytext=(xa, top), zorder=4,
                            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=col, lw=0.8,
                                            shrinkA=0, shrinkB=0))
                ax.text(i, top + 1.5, f"{change:+.0f}%".replace("-", "−"), ha="center", va="bottom",
                        fontsize=6.4, fontweight="bold", color=col)
            ax.set_xticks(range(3), OPS, fontsize=6.6)
            ax.set_xlim(-0.6, 2.6)
            ax.set_ylim(0, 160)
            ax.grid(axis="y", color="#E6E9EC", lw=0.5); ax.set_axisbelow(True)
            ax.text(0.5, -0.2, tag, transform=ax.transAxes, ha="center", va="top", fontsize=7.2, color=INK)
        axes[0].set_ylabel("Time per call (ms)", labelpad=2)
        axes[1].tick_params(axis="y", length=0)
        h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (DEFAULT, DETERMINISTIC)]
        fig.legend(h, ["Default PyTorch kernels", "Deterministic kernels"], loc="upper center", bbox_to_anchor=(0.56, 1.0), ncol=2,
                   frameon=False, fontsize=6.6, handlelength=1.0, handleheight=0.8, columnspacing=1.2)
        save(fig, out, "supp_kernel_cost")


def draw_fig08_delay(s, add, out):
    """Section V-C, Fig. 8: Decode-time reduction of #4 against reference Decode under delay d
    (stride mode), mean (solid) and p99 (dashed). The shaded bands are the 10th-90th percentile delays of the
    real-time runs (medians d = 16 for RESPECT and 23 for #4).
    The nominal-driving set at d = 16, 20, 23 uses the added earlier frames (delay_observed/); d = 40 of the
    nominal-driving set covers the 578 frames with a previous frame at t - 40."""
    ds = [1, 2, 3, 5, 10, 16, 20, 23, 40]
    col = {"event": "#B0303A", "general": "#1F5F8B"}
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    bands = add["realtime_delay"]
    for (name, label, c, ha) in (("RESPECT run", "RESPECT", "#DCEFE6", "right"), ("#4 run", "#4", "#E3E8EE", "left")):
        b = bands[name]
        ax.axvspan(b["p10"], b["p90"], color=c, lw=0, zorder=0)
        ax.text(b["p90"] + 0.3 if ha == "right" else b["p10"] - 0.3, 101, label, ha=ha, va="bottom", fontsize=5.8,
                color="#5B6770", clip_on=False)
    for k in ("event", "general"):
        marker = "o" if k == "event" else "s"
        v = s["sets"][k]
        kk = v["configs"]["K"]["latency_ms"]
        ext = s["section6"]["delay_extension"][k]["rows"]
        mean, p99 = [], []
        for d in ds:
            q = f"{d}_stride"
            if f"{k}_{q}" in add["observed_delay"] and (d in (16, 23) or k == "general"):
                r = add["observed_delay"][f"{k}_{q}"]; m, p = r["mean_ms"], r["p99_ms"]
            elif d <= 20:
                r = v["delay"]["1" if d == 1 else q]["latency_ms"]; m, p = r["mean"], r["p99"]
            else:
                r = ext[q]; m, p = r["mean_ms"], r["p99_ms"]
            mean.append(100 - 100 * m / kk["mean"]); p99.append(100 - 100 * p / kk["p99"])
        ax.plot(ds, mean, "-", color=col[k], lw=1.6, marker=marker, ms=3.4, zorder=4)
        ax.plot(ds, p99, ls=(0, (3, 1.6)), color=col[k], lw=1.3, marker=marker, ms=3.4, mfc="white", mew=1.0, zorder=3)
    ax.set_xscale("log"); ax.set_xlim(0.9, 45)
    ax.set_xticks([1, 2, 3, 5, 10, 16, 23, 40], ["1", "2", "3", "5", "10", "16", "23", "40"]); ax.minorticks_off()
    ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Decode-time reduction\nvs. Reference (%)", fontsize=7)
    ax.set_xlabel("Frame-index difference $d$ (frames)", fontsize=7)
    ax.grid(axis="y", color="#E6E9EC", lw=0.5); ax.set_axisbelow(True)
    h = [plt.Line2D([], [], color=col["event"], lw=1.6, marker="o", ms=3.4),
         plt.Line2D([], [], color=col["general"], lw=1.6, marker="s", ms=3.4),
         plt.Line2D([], [], color="#5B6770", lw=1.6, marker="o", ms=3.4),
         plt.Line2D([], [], color="#5B6770", lw=1.3, ls=(0, (3, 1.6)), marker="o", ms=3.4, mfc="white")]
    ax.legend(h, ["Event window", "Nominal driving", "Mean (filled)", "p99 (open)"], loc="lower left", ncol=2, frameon=False,
              fontsize=6.2, handlelength=2.0, columnspacing=1.0)
    save(fig, out, "fig08_delay")


def realtime_rows(summary):
    """Fig. 9 rows. The #0 and #4 runs (PyTorch 2.8) and the other runs (PyTorch 2.11) come from separate
    measurements; their runs are not pooled."""
    slow = summary["section6"]["realtime"]["configs"]
    fast = summary["section6"]["stage_link"]["configs"]
    rows = []
    for name, code, source, same_weights in (
        ("Public impl. (#0)", "S0", slow, True),
        ("RESPECT Decode (#4)", "S4", slow, True),
        ("RESPECT (#5)", "S4F", fast, True),
        ("FlashDrive BF16", "FC8", fast, False),
        ("FlashDrive +\nRESPECT Decode", "D8", fast, False),
    ):
        run = source[code]
        stage = run["stage_mean_ms"]
        stages = [stage["input_ms"] + stage["prefill_ms"], stage["decode_ms"], stage["flow_ms"]]
        if source is slow:
            mean, maximum = run["reaction_s"]["mean"], run["reaction_s"]["max"]
        else:
            mean, maximum = run["reaction_mean_s"], run["reaction_max_s"]
        rows.append(dict(name=name, code=code, stages_s=np.asarray(stages) / 1000,
                         reaction_mean_s=mean, reaction_max_s=maximum, same_weights=same_weights))
    return rows


def draw_fig09_realtime_breakdown(summary, out):
    """Section V-D, Fig. 9: (a) mean stage times per processed frame and (b) mean and observed maximum event
    response latency over the 50 runs (10 event clips x 5 start offsets) of each configuration."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    rows = realtime_rows(summary)
    colors = [STAGE_COLORS["input_prefill"], STAGE_COLORS["decode"], STAGE_COLORS["flow"]]
    ys = [0, 1, 2, 3.6, 4.6]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.9), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.12))
    fig.subplots_adjust(left=0.31, right=0.98, bottom=0.19, top=0.84)
    for row, y in zip(rows, ys):
        if row["code"] == "S4F":
            for ax in (a, b):
                ax.axhspan(y - .45, y + .45, color="#E6F2EC", zorder=0)
        left = 0.
        for value, color in zip(row["stages_s"], colors):
            a.barh(y, value, left=left, height=.62, color=color, edgecolor="white", lw=.6, zorder=2)
            left += value
        a.text(left + .06, y, f"{left:.2f}", va="center", fontsize=8, fontweight="bold")
        a.text(-.04, y, row["name"], ha="right", va="center", transform=a.get_yaxis_transform(), fontsize=8,
               linespacing=1.0, fontweight="bold" if row["code"] == "S4F" else "normal")
        color = PUB_COLOR if row["same_weights"] else FD_COLOR
        mean, maximum = row["reaction_mean_s"], row["reaction_max_s"]
        b.plot([mean, maximum], [y, y], color=color, alpha=.6, lw=1.4)
        b.plot(maximum, y, marker="|", ms=13, mew=1.4, color=color, alpha=.6)
        b.plot(mean, y, "o", ms=7, color=color, mec="white", mew=.8)
        b.text(mean - .32, y, f"{mean:.2f}", ha="right", va="center", fontsize=8, fontweight="bold")
        b.text(maximum + .22, y, f"{maximum:.1f}", va="center", fontsize=7.5, color="#5B6770")
    for y, name, color in ((-.72, "Same model weights", PUB_COLOR), (2.9, "Changed model weights", FD_COLOR)):
        a.text(-.04, y, name, ha="right", va="center", transform=a.get_yaxis_transform(), fontsize=8,
               fontweight="bold", color=color)
    for ax in (a, b):
        ax.set(ylim=(5.25, -1.05), yticks=[])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", color="#E3E7EA", lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=8)
    a.set(xlim=(0, 3.95), xticks=[0, 1, 2, 3], xlabel="Per-frame processing time (s)")
    b.set(xlim=(0, 9.6), xticks=[0, 2, 4, 6, 8], xlabel="Event response latency (s)")
    for ax, label in ((a, "(a)"), (b, "(b)")):
        box = ax.get_position()
        fig.text((box.x0 + box.x1) / 2, 0.02, label, ha="center", fontsize=8)
    handles = [Patch(color=c, label=n) for c, n in zip(colors, ("Input + Prefill", "Decode", "Flow"))]
    handles += [Line2D([], [], marker="o", ls="none", color="#5B6770", label="Mean"),
                Line2D([], [], color="#5B6770", label="Observed max")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.62, 1), ncol=5, frameon=False, fontsize=8,
               handlelength=1.4, columnspacing=1)
    fig.savefig(out / "fig09_realtime_breakdown.png", dpi=220, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def draw_fig10_realtime_timeline(root, out):
    """Section V-D, Fig. 10: one clip and start offset of the real-time runs (clip 61d3622b, start phase 24): the inputs
    arriving every 0.1 s and every processing cycle of the #0 and #4 runs as input preparation + Prefill, Decode and
    Flow; the arrow is the event response latency (arrival of F_E to the first trajectory from a frame at or after
    F_E)."""
    clip, phase = "61d3622b", 24
    x0, x1, show_until = -3.85, 6.1, 5.5
    ink, muted, light, c_pf, c_fl, c_ev = ("#1E262C", "#5B6770", "#C9CFD4", STAGE_COLORS["input_prefill"],
                                              STAGE_COLORS["flow"], "#B0303A")
    c_dec = {"S0": STAGE_COLORS["decode"], "S4": STAGE_COLORS["decode"]}
    rows = [json.loads(line) for line in (root / "realtime" / "cycles.jsonl").read_text().splitlines() if clip in line]
    runs = {c: sorted([r for r in rows if r["phase"] == phase and r["cfg"] == c], key=lambda r: r["g"]) for c in ("S0", "S4")}
    e, g0 = runs["S0"][0]["e"], runs["S0"][0]["g0"]
    te = (e - g0) * 0.1
    first = {c: next(r for r in rr if r["g"] >= e) for c, rr in runs.items()}
    runs = {c: [r for r in rr if r["t_start"] - te <= show_until] for c, rr in runs.items()}
    y = {"in": 2.25, "S0": 1.15, "S4": 0.0}
    hgt = 0.34
    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    fig.subplots_adjust(left=0.20, right=0.99, top=0.80, bottom=0.17)
    processed = {r["g"] for c in runs for r in runs[c]}
    for g in range(g0, g0 + int((x1 - (g0 - e) * 0.1) / 0.1) + 1):
        x = (g - g0) * 0.1 - te
        if x > x1:
            break
        hit = g in processed
        ax.plot([x, x], [y["in"] - 0.13, y["in"] + 0.13], color=ink if hit else light, lw=0.8 if hit else 0.5,
                solid_capstyle="butt", zorder=2)
    for c, rr in runs.items():
        for r in rr:
            st = r["t_start"] - te
            if st > x1:
                break
            for a, b, cl in ((r["t_start"], r["t_prefill"], c_pf), (r["t_prefill"], r["t_decode"], c_dec[c]),
                             (r["t_decode"], r["t_pub"], c_fl)):
                ax.barh(y[c], b - a, left=a - te, height=hgt, color=cl, edgecolor="white", linewidth=0.5, zorder=3)
            k = r["g"] - e
            ax.text(st + 0.06, y[c] + hgt / 2 + 0.06, "E" if k == 0 else f"E{k:+d}".replace("-", "\u2212"), ha="left",
                    va="bottom", fontsize=5.6, color=ink)
        t_pub = first[c]["t_pub"] - te
        ya = y[c] - hgt / 2 - 0.16
        ax.annotate("", xy=(t_pub, ya), xytext=(0, ya), arrowprops=dict(arrowstyle="<->", color=c_ev, lw=0.7,
                                                                        shrinkA=0, shrinkB=0))
        ax.text(t_pub / 2, ya - 0.05, f"Event response latency {t_pub:.2f} s", ha="center", va="top", fontsize=5.6,
                color=c_ev)
    ax.plot([0, 0], [-0.75, y["in"] + 0.42], color=c_ev, lw=0.7, ls=(0, (3, 2)), zorder=4, clip_on=False)
    ax.text(0, y["in"] + 0.46, r"$F_E$ arrives", ha="center", va="bottom", fontsize=5.8, color=c_ev)
    ax.text(x0 + 0.02, y["in"] + 0.18, "Inputs arriving every 0.1 s", ha="left", va="bottom", fontsize=5.8, color=muted)
    ax.set_yticks([y["in"], y["S0"], y["S4"]], ["Sensor input", "#0", "#4"], fontsize=6.6)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(x0, x1); ax.set_ylim(-0.75, 2.95)
    ax.set_xlabel(r"Time from the arrival of $F_E$ (s)", fontsize=6.6, labelpad=1.5)
    ax.tick_params(axis="x", labelsize=6.6)
    hd = [plt.Rectangle((0, 0), 1, 1, color=c_pf), plt.Rectangle((0, 0), 1, 1, color=c_dec["S0"]),
          plt.Rectangle((0, 0), 1, 1, color=c_fl), plt.Line2D([], [], color=ink, lw=0.8),
          plt.Line2D([], [], color=light, lw=0.8)]
    fig.legend(hd, ["Input + Prefill", "Decode", "Flow", "Processed input", "Discarded input"],
               loc="upper center", bbox_to_anchor=(0.55, 1.0), ncol=3, frameon=False, fontsize=5.5,
               handlelength=0.9, handletextpad=0.3, columnspacing=0.6)
    for ext in ("png",):
        fig.savefig(out / f"fig10_realtime_timeline.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def draw_fig07_minade(root, out):
    """Section V-B, Fig. 7: minADE6 of RESPECT (measured with #4, which gives the same CoC) and of #0' against #0 on the same
    frames; a point on the diagonal (y = x) has the same error as #0, a point in the shaded region a larger one."""
    fd = {(r["clip_id"], r["frame_idx"]): r["fd_minADE6_m"]
          for r in map(json.loads, (root / "flashdrive_quality" / "fd_quality.jsonl").read_text().splitlines())}
    lim = 9.0
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.05))
    fig.subplots_adjust(left=0.115, right=0.985, top=0.86, bottom=0.29, wspace=0.30)
    for ax, (k, title) in zip(axs, (("event", "(a) Event window (400 frames)"), ("general", "(b) Nominal driving (600 frames)"))):
        rows = [json.loads(line) for line in (root / "main" / f"frames_{k}.jsonl").read_text().splitlines()]
        b = np.array([r["reference_minADE6_m"] for r in rows])
        s4 = np.array([r["flow"]["s4_minADE6_m"] for r in rows])
        f = np.array([fd[(r["clip_id"], r["frame_idx"])] for r in rows])
        ax.fill_between([0, lim], [0, lim], [lim, lim], color="#F6E6E4", lw=0, zorder=0)
        ax.plot([0, lim], [0, lim], color="#5B6770", lw=0.7, zorder=1)
        ax.text(8.0, 8.55, "$y=x$", rotation=45, ha="center", va="center", fontsize=5.4, color="#5B6770")
        ax.scatter(b, f, marker="^", s=6, color=FD_COLOR, alpha=0.6, lw=0, zorder=2)
        ax.scatter(b, s4, s=4.5, color=RESPECT_COLOR, lw=0, zorder=3)
        ax.set(xlim=(0, lim), ylim=(0, lim), xticks=[0, 3, 6, 9], yticks=[0, 3, 6, 9], aspect="equal")
        ax.tick_params(labelsize=6)
        ax.set_xlabel("minADE$_6$ of #0 (m)", fontsize=6.0, labelpad=1)
        ax.set_title(title, y=-0.56, fontsize=6.8)
    axs[0].set_ylabel("minADE$_6$ of each configuration (m)", fontsize=6.0, labelpad=1)
    fig.legend([plt.Line2D([], [], marker="o", ls="None", color=RESPECT_COLOR, ms=3.2),
                plt.Line2D([], [], marker="^", ls="None", color=FD_COLOR, ms=3.8)],
               ["RESPECT", "FlashDrive BF16 (#0\u2032)"], loc="upper center", ncol=2, frameon=False, fontsize=6.0,
               handletextpad=0.2, columnspacing=1.2)
    for ext in ("png",):
        fig.savefig(out / f"fig07_minade.{ext}", dpi=220)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    root = Path(args.root)
    out, supp = Path(args.out) / "recomputed", Path(args.out) / "supplement"
    out.mkdir(parents=True, exist_ok=True)
    supp.mkdir(parents=True, exist_ok=True)
    s = json.loads((root / "summary.json").read_text())
    draw_fig04_decode_time(s, out)
    draw_fig05_coc_agreement(s, out)
    draw_fig06_sources_event_timeline(s, root, out)
    draw_fig07_minade(root, out)
    add = json.loads((root / "summary_additions.json").read_text())
    draw_fig08_delay(s, add, out)
    draw_fig09_realtime_breakdown(s, out)
    draw_fig10_realtime_timeline(root, out)
    if s.get("dev"):
        draw_supp_n_select(s, supp)
        draw_supp_tile_boundary(s, supp, root)
    draw_supp_kernel_cost(s, supp)
    print(f"figures written to {out} and {supp}")


if __name__ == "__main__":
    main()
