# RESPECT

**Output-preserving speculative decoding for reasoning driving models.**

RESPECT shortens the time a reasoning vision-language-action (VLA) driving model needs to
deliver a trajectory, while delivering, for each input, the outputs of the reference
execution: the public implementation's Prefill and Flow with greedy BF16 token-by-token decoding.
It pairs **RESPECT Decode**, which first verifies previously completed reasoning (CoC) in
the current frame, with output-preserving **Prefill and Flow acceleration**.

[Results](#results) · [Quick start](#quick-start) · [How it works](#how-it-works) ·
[Documentation](#documentation) · [Reproduction guide](REPRODUCE.md) ·
[Raw results](results/paper/README.md) · [Figures](figures/README.md)

![Crosswalk comparison of the long-delay reference, FlashDrive, and RESPECT](figures/fig01_crosswalk_overview.png)

*Paper Fig. 1. In one closed-loop crosswalk run of each, the long-delay reference applies the
reference outputs at the public implementation's per-frame processing time, so its first yielding
trajectory would arrive only after contact; FlashDrive's released setting delivers earlier, but its
CoCs and trajectories differ from the reference outputs for the same inputs; RESPECT delivers at
the same time as FlashDrive and reproduces the reference CoC and trajectory for each input bit
for bit.*

## Results

Jetson AGX Thor (120 W, locked clocks), Alpamayo 1.5, BF16, greedy decoding.
Section and figure numbers follow the paper.

| Evaluation | Result | Output preservation |
|---|---|---|
| Offline Decode (Sec. V-B, 400 event-window + 600 nominal-driving frames) | mean Decode time −88.7% / −91.3% vs. reference Decode; −64.7% / −66.5% vs. FlashDrive BF16 | CoC and every KV entry bitwise equal to reference Decode on 1,000/1,000 frames |
| Real-time replay (Sec. V-D, 10 event clips × 5 start offsets) | per-frame processing time 3.28 s → 1.73 s; event response latency 5.34 s → 2.84 s (−47%) | CoCs and byte hashes of the FP32 trajectories equal to the reference execution on all 295 processed inputs |
| Closed-loop crosswalk simulation (Sec. V-E, 10 runs) | minimum pedestrian clearance 3.02 m (reference outputs at the public implementation's delay: contact; FlashDrive: 1.26 m in BF16, 1.10–1.46 m in its released setting) | all 50 processed inputs bitwise equal to the reference outputs |

The reference for Decode is *reference Decode*: greedy token-by-token decoding of the same model
on the same deterministic kernels (`K` in the code and raw results).
The references for Prefill and Flow are public Prefill and public Flow, the public implementation's stages as released, on identical inputs.
The closed-loop simulator of Sec. V-E is not part of this repository.

![Decode time of every configuration](figures/fig04_decode_time.png)

*Paper Fig. 4. Mean (left number), observed maximum (right number), and p99 (gray) Decode time;
reference Decode takes one forward pass per CoC token, RESPECT Decode (`#4`) 1.80 / 1.22
passes per CoC on average.*

## Quick start

**Without a GPU (seconds).** Recompute every reported statistic and the measurement figures
from the published raw results:

```bash
python -m pip install numpy matplotlib
python scripts/summarize.py results/paper
python scripts/summarize_additions.py results/paper
python scripts/make_figures.py results/paper --out figures
```

The last command writes `figures/recomputed/` (paper Figs. 4–10 from the raw data) and
`figures/supplement/`. [REPRODUCE.md](REPRODUCE.md) maps each paper number to its script,
raw file, JSON field, and expected value.

**On Jetson AGX Thor.** After the [installation](docs/environment.md) and Hugging Face login
(`nvidia/Alpamayo-1.5-10B`, `z-lab/Alpamayo-1.5-10B-DFlash`,
`nvidia/PhysicalAI-Autonomous-Vehicles` are gated), run RESPECT Decode on two frames and
check tokens and committed KV against reference Decode:

```bash
python examples/decode.py --inputs runs/example_inputs --prepare-inputs-only   # CPU: build two inputs
python examples/decode.py --inputs runs/example_inputs --out runs/decode_example.json
```

Each frame prints `tokens_equal=True, kv_equal=True, eos=True`. The example runs RESPECT
Decode (`#4`) only; full real-time replay and all paper measurements are in
[REPRODUCE.md](REPRODUCE.md#runs).

## How it works

**RE**use-based **SPEC**ulative decoding with **T**emporal drafts.
A reasoning driving model such as [Alpamayo 1.5](https://github.com/NVlabs/alpamayo1.5)
generates a Chain of Causation (CoC) token by token before Flow generates the trajectory.
Each input holds the four most recent images from each of four cameras and 16 ego-history
steps, both sampled every 0.1 s, so consecutive frames share 12 of 16 images and 15 of 16
history steps. The CoCs of adjacent frames fully
match in 79.1% of event-clip and 89.6% of nominal-driving pairs, and one of the four most recent
CoCs fully matches the current one in 78.3% of event-window and 92.5% of nominal-driving frames.

![RESPECT Decode rounds](figures/fig02_respect_decode.png)

*Paper Fig. 2. RESPECT Decode verifies previous CoCs in the initial round and, when needed,
draft and retrieved candidates in continuation rounds.*

RESPECT Decode has three techniques (paper Sec. IV, Algorithm 1):

1. **Building the initial trie from previous CoCs.** The $N = 4$ most recent completed CoCs
   are deduplicated, filtered by the first token, and merged into one verification trie that
   the target model verifies in one forward pass.
2. **Building continuation tries from draft and retrieved candidates.** If the CoC is not
   complete, each continuation round merges FD-DFlash draft candidates and datastore
   continuations into a trie of at most $B = 64$ nodes, rooted at the pending token.
3. **Preserving outputs in batched verification with deterministic kernels.** Triton kernels
   keep the reduction order and cast points of reference Decode regardless of how many
   tokens are verified together or where their keys and values lie in the KV buffer
   (paper Condition 2, Lemma 1, Theorem 1).

![Reduction order over non-contiguous KV slots](figures/fig03_reduction_order.png)

*Paper Fig. 3. Slot-grouped pairwise reduction (a) can change with the trie; RESPECT
accumulates the Prefill tokens first and then the visible CoC tokens one at a time in logical
order (b).*

**Prefill and Flow** keep the operations of the public implementation: fused element-wise
kernels with the public cast points, batched vision attention, and one recorded CUDA Graph of a
Flow integration step for each KV length (CoC lengths 8–64 recorded during warm-up).

## Documentation

| Need | Document |
|---|---|
| Paper figure, table, equation, or section → file in this repository | [Manuscript map](docs/manuscript_map.md) |
| A paper number → script, raw file, field, expected value | [REPRODUCE.md](REPRODUCE.md#paper-item--source) |
| Reference execution, M-RoPE position offset, rounds, pending token, conditions | [Method details](docs/method_details.md) |
| Data, timing boundaries, warm-up, real-time replay, statistics | [Evaluation protocol](docs/evaluation_protocol.md) |
| Setting selection, ablations, energy and memory, supplementary analyses | [Supplement](docs/supplement.md) |
| Scored frames, history frames, consecutive-frame pairs | [Data](data/README.md) |
| Raw result files and fields | [Result inventory](results/paper/README.md) |
| Hardware, PyTorch setups, versions | [Environment](docs/environment.md) |
| Cited sources | [References](docs/references.md) |

## Installation

Tested on Jetson AGX Thor, JetPack 7.2, CUDA 13.0, Python 3.12. Two PyTorch setups are supported
([details](docs/environment.md)):

- **Reproducing the paper:** PyTorch 2.8.0 built from source with
  [`environment/pytorch-v2.8.0-thor.patch`](environment/pytorch-v2.8.0-thor.patch).
- **Using RESPECT:** the wheel `torch==2.11.0+cu130` with Triton 3.7.1. RESPECT Decode stays
  bitwise equal to reference Decode; tokens, times, and trajectories differ slightly from
  the PyTorch 2.8 measurements.

In an existing Alpamayo 1.5 environment (commit `2eff703`), install without dependency
resolution so that pip does not replace PyTorch:

```bash
pip install --no-deps -e .
```

## Layout

```
respect/            library
  candidates/       previous-CoC trie, datastore, FD-DFlash draft tree
  decoding/         fixed-capacity KV buffer, trie verification, RespectDecoder, reference Decode
  kernels/          Triton matmul, RMSNorm, and attention with a fixed reduction order
  alpamayo/         Alpamayo 1.5 loading, Prefill, Flow trajectories, power sampling
  eval/             evaluation frames, per-frame candidate sources, real-time metrics
  system/           output-preserving Prefill and Flow (fused kernels, Flow CUDA Graphs)
scripts/            selection, evaluation, real-time replay, aggregation, figure scripts
baselines/          FlashDrive BF16 baseline and its stages linked with RESPECT Decode
examples/           two-frame RESPECT Decode example
data/               evaluated and development clips, frames, and reference CoCs
results/paper/      raw results of the paper
figures/            paper Figs. 1–11; recomputed/ and supplement/ from results/paper
docs/               method, protocol, supplement, environment, references, manuscript map
environment/        PyTorch patch and package list of the tested environment
tests/              unit tests and bitwise kernel checks
```

## License

Apache-2.0. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the vendored FD-DFlash
network (MIT) and the licenses of models and data.
