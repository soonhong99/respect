# Paper figures, tables, equations, and sections

This guide maps the figures, table, algorithm, conditions, and equations of the RESPECT paper to
files in this repository. [REPRODUCE.md](../REPRODUCE.md#paper-item--source) maps every reported
number to its script, raw file, JSON field, and expected value.

## 1. Figures

The manuscript renderings are in [`figures/`](../figures); `scripts/make_figures.py` redraws the data
figures from `results/paper` into `figures/recomputed/` with the same numbers
([figure index](../figures/README.md)).

| Paper | Section | Content | Manuscript rendering | Recomputed from raw data |
|---|---|---|---|---|
| Fig. 1 | I | Crosswalk comparison of three executions | [`fig01_crosswalk_overview.png`](../figures/fig01_crosswalk_overview.png) | — (illustration of Sec. V-E) |
| Fig. 2 | IV-A | Initial and continuation rounds of RESPECT Decode | [`fig02_respect_decode.png`](../figures/fig02_respect_decode.png) | — (illustration) |
| Fig. 3 | IV-D | Slot-grouped pairwise vs. fixed logical-order reduction | [`fig03_reduction_order.png`](../figures/fig03_reduction_order.png) | — (illustration; values from `scripts/run_kernel_order.py`) |
| Fig. 4 | V-B | Decode time and forward passes per CoC of every configuration | [`fig04_decode_time.png`](../figures/fig04_decode_time.png) | [`recomputed/fig04_decode_time.png`](../figures/recomputed/fig04_decode_time.png) |
| Fig. 5 | V-B | Consecutive-frame CoC agreement; frames and Decode time by initial-round completion | [`fig05_coc_agreement.png`](../figures/fig05_coc_agreement.png) | [`recomputed/fig05_coc_agreement.png`](../figures/recomputed/fig05_coc_agreement.png) |
| Fig. 6 | V-B | Continuation candidate sources; Decode time around the event start | [`fig06_sources_event_timeline.png`](../figures/fig06_sources_event_timeline.png) | [`recomputed/fig06_sources_event_timeline.png`](../figures/recomputed/fig06_sources_event_timeline.png) |
| Fig. 7 | V-B | Frame-by-frame minADE6 against the public implementation | [`fig07_minade.png`](../figures/fig07_minade.png) | [`recomputed/fig07_minade.png`](../figures/recomputed/fig07_minade.png) |
| Fig. 8 | V-C | Decode-time reduction under frame-index difference $d$ | [`fig08_delay.png`](../figures/fig08_delay.png) | [`recomputed/fig08_delay.png`](../figures/recomputed/fig08_delay.png) |
| Fig. 9 | V-D | Real-time per-frame processing time and event response latency | [`fig09_realtime_breakdown.png`](../figures/fig09_realtime_breakdown.png) | [`recomputed/fig09_realtime_breakdown.png`](../figures/recomputed/fig09_realtime_breakdown.png) |
| Fig. 10 | V-D | Real-time replay timeline of `#0` and `#4` | [`fig10_realtime_timeline.png`](../figures/fig10_realtime_timeline.png) | [`recomputed/fig10_realtime_timeline.png`](../figures/recomputed/fig10_realtime_timeline.png) |
| Fig. 11 | V-E | Closed-loop crosswalk simulation | [`fig11_closed_loop.png`](../figures/fig11_closed_loop.png) | — (simulator not in this repository) |

Supplementary figures (`figures/supplement/`) are listed in the [figure index](../figures/README.md).

## 2. Table, algorithm, conditions, and results

| Paper item | Section | Repository |
|---|---|---|
| Table I (related acceleration methods) | II | [Supplement §6](supplement.md#6-comparison-with-related-acceleration-methods) |
| Condition 1 (output preservation) | III-B2 | [Method details §2](method_details.md#2-accelerated-execution-and-output-preservation); `results/paper/raw_bits/` |
| Algorithm 1 (RESPECT Decode) | IV-A | [Method details §3–5](method_details.md#3-rounds-and-round-state); [`respect/decoding/respect.py`](../respect/decoding/respect.py) |
| Condition 2 (batched verification), Lemma 1, Theorem 1 | IV-D | [Method details §7](method_details.md#7-preserving-outputs-in-batched-verification); `results/paper/kernel_conditions/` |
| Output-preserving Prefill and Flow | IV-E | [Method details §9](method_details.md#9-output-preserving-prefill-and-flow); [`respect/system/`](../respect/system) |
| Configurations `#0`–`#5` | V-A | [Supplement §1](supplement.md#1-configurations) |
| Candidate settings ($N$, $B$, draft tree) | V-A | [Supplement §2](supplement.md#2-setting-selection-on-the-development-set) |
| Decode time, output preservation, recorded-path error | V-B | [Supplement §3–4](supplement.md#3-ablations); `summary.json: sets.*` |
| Reuse of delayed CoCs | V-C | `summary.json: sets.*.delay`, `summary_additions.json: observed_delay` |
| Real-time execution | V-D | `summary.json: section6.realtime`, `section6.stage_link`; [evaluation protocol §6, §8](evaluation_protocol.md#6-real-time-execution) |
| Closed-loop crosswalk simulation | V-E | not in this repository |
| Resource cost (energy, memory) | V-F | [Supplement §5](supplement.md#5-energy-and-memory) |

## 3. Equations

| Paper | Content | Repository |
|---|---|---|
| Eq. (1) | Reference execution: Prefill, Decode, Flow with $\delta_i$ | [Method details §1](method_details.md#1-reference-execution-and-reference-decode) |
| Eqs. (2)–(4) | Greedy rule, reference Decode, reference outputs | [Method details §1](method_details.md#1-reference-execution-and-reference-decode); [`respect/decoding/`](../respect/decoding) |
| Eqs. (5)–(9) | Processing cycle, frame scheduling, event response latency | [Evaluation protocol §6](evaluation_protocol.md#6-real-time-execution); [`respect/eval/`](../respect/eval) |
| Eq. (10) | History $\mathcal H_i$ | [Method details §4](method_details.md#4-initial-trie-from-previous-cocs) |
| Eq. (11) | Accepted path | [Method details §3](method_details.md#3-rounds-and-round-state); [`respect/decoding/acceptance.py`](../respect/decoding/acceptance.py) |
| Eq. (12) | Decode time | [Method details §6](method_details.md#6-decode-time) |
| Eqs. (13)–(14) | Round invariant and forward-pass bound | [Method details §7](method_details.md#7-preserving-outputs-in-batched-verification) |

## 4. Regenerating the figures

Run the [documented commands](../REPRODUCE.md#recompute-the-saved-results) to recompute
`summary.json`, `summary_additions.json`, `figures/recomputed/`, and `figures/supplement/` from the
saved raw measurements without a GPU.
