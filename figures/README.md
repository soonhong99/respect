# Figures

## Paper figures (`figures/`)

The eleven figures of the paper, rendered from the manuscript at the same numbering.
Figs. 1–3 are illustrations, and Fig. 11 comes from the closed-loop simulator, which is not
part of this repository; the other figures are drawn from the raw results in
[`results/paper`](../results/paper).

| File | Paper | Section | Content |
|---|---|---|---|
| `fig01_crosswalk_overview.png` | Fig. 1 | I | Crosswalk comparison of the long-delay reference, FlashDrive, and RESPECT |
| `fig02_respect_decode.png` | Fig. 2 | IV-A | Initial and continuation rounds of RESPECT Decode |
| `fig03_reduction_order.png` | Fig. 3 | IV-D | Slot-grouped pairwise reduction vs. fixed logical order |
| `fig04_decode_time.png` | Fig. 4 | V-B | Decode time and forward passes per CoC of every configuration |
| `fig05_coc_agreement.png` | Fig. 5 | V-B | (a) Consecutive-frame CoC agreement; (b) frames and Decode time by initial-round completion |
| `fig06_sources_event_timeline.png` | Fig. 6 | V-B | (a)–(b) continuation candidate sources; (c)–(d) Decode time around the event start |
| `fig07_minade.png` | Fig. 7 | V-B | Frame-by-frame minADE6 against the public implementation |
| `fig08_delay.png` | Fig. 8 | V-C | Decode-time reduction under frame-index difference $d$ |
| `fig09_realtime_breakdown.png` | Fig. 9 | V-D | Real-time per-frame processing time and event response latency |
| `fig10_realtime_timeline.png` | Fig. 10 | V-D | Real-time replay timeline of `#0` and `#4` on one event |
| `fig11_closed_loop.png` | Fig. 11 | V-E | Closed-loop crosswalk simulation |

## Recomputed figures (`figures/recomputed/`)

`python scripts/make_figures.py results/paper --out figures` redraws the data figures from the
raw results with the same numbering, values, labels, and colors as the paper; font sizes and
spacing can differ slightly.

| File | Paper |
|---|---|
| `fig04_decode_time.png` | Fig. 4 |
| `fig05_coc_agreement.png` | Fig. 5 |
| `fig06_sources_event_timeline.png` | Fig. 6 |
| `fig07_minade.png` | Fig. 7 |
| `fig08_delay.png` | Fig. 8 |
| `fig09_realtime_breakdown.png` | Fig. 9 |
| `fig10_realtime_timeline.png` | Fig. 10 |

## Supplementary figures (`figures/supplement/`)

| File | Content | Document |
|---|---|---|
| `supp_n_select.png` | Development-set sweep over the history window $N$ | [Supplement §2](../docs/supplement.md#2-setting-selection-on-the-development-set) |
| `supp_tile_boundary.png` | Forward-pass time across the 64-to-65 node query-tile boundary | [Supplement §2](../docs/supplement.md#2-setting-selection-on-the-development-set) |
| `supp_kernel_cost.png` | Per-call time with default vs. deterministic kernels | [Supplement §3](../docs/supplement.md#3-ablations) |
