# Evaluation protocol

This document details the evaluation conditions, timing boundaries, and statistical resampling
rules of paper Sec. V. [Method details](method_details.md) define the acceptance and
output-preservation references, and [the data inventory](../data/README.md) explains clip
selection, scored frames, and preceding history.

| Topic | Explanation |
|---|---|
| Evaluation and development data | [1. Data scope](#1-data-scope) |
| Offline candidates and execution delay | [2. Offline comparison](#2-offline-comparison) |
| Development-frame timing combination | [3. Setting selection](#3-setting-selection) |
| Included and excluded operations | [4. Decode timing boundary](#4-decode-timing-boundary) |
| Warm-up, repetition and confidence intervals | [5. Repetition and statistics](#5-repetition-and-statistics) |
| Actual arrival, processing and publication times | [6. Real-time execution](#6-real-time-execution) |
| Ground-truth trajectory error and fixed noise | [7. Trajectory evaluation](#7-trajectory-evaluation) |
| Timing, event alignment and comparison environments | [8. Real-time result interpretation](#8-real-time-result-interpretation) |

## 1. Data scope

The offline evaluation scores 400 event-window frames from 10 clips and 600 nominal-driving frames
from 60 clips of [NVIDIA PhysicalAI-Autonomous-Vehicles](references.md#models-and-data) (Sec. V-A).
The separate development sets score 600 event-window frames from 15 clips and 300 nominal-driving
frames from 30 clips. Preceding frames supply previous CoCs; they are separate from the scored
frames used to report Decode performance.

The [selection rationale and frame counts](../data/README.md#selection-and-frame-scope) distinguish
these scopes, including the consecutive-frame pairs of CoC agreement (Sec. V-B, Fig. 5(a)): 1,390
event-clip and 2,340 nominal-driving pairs drawn from the evaluation frames and the preceding 100
and 30 frames of each clip.

## 2. Offline comparison

The offline $d = 1$ condition assumes that the immediately preceding frame's completed CoC is
available (Sec. V-B). It gives the configurations the same inputs and previous CoCs, so their Decode
costs are compared under the same candidate history. In execution, $d = 1$ corresponds to
processing every frame at its 0.1 s arrival interval; the offline comparison does not establish
that the full pipeline achieves that cycle time on Thor.

Both offline development and evaluation use previous-frame CoCs obtained by processing the same
clip in advance with the public implementation (`#0`), for the initial candidates and the run-time
index (drive index in the code) (Sec. V-A). In real-time execution, RESPECT Decode instead uses only
CoCs completed earlier in that same run (Sec. III-C, Sec. V-D). Candidate differences affect
acceptance length rather than the output determined by target verification; real-time runs
separately evaluate reuse of the system's own outputs.

For configurations `#0`–`#4`, public Prefill is executed once per frame, and every configuration
starts from the same outputs of public Prefill: the initial KV cache, the Prefill logits, the
features that seed FD-DFlash, and the M-RoPE position offset $\delta_i$ (Sec. V-A).
All configurations use the fixed prompt of the public implementation without its optional
navigation text. FlashDrive BF16 (`#0′`) uses its own Prefill and processes each clip's consecutive
frames in order so that its intended image-KV reuse condition holds.

All configurations use greedy decoding at temperature 0 (`#0` runs the public implementation with greedy token
selection in place of its default sampling at temperature 0.6 and top-p 0.98); FlashDrive's W4A8 quantization is
disabled for the BF16 comparison, while its streaming, DFlash, and compilation optimizations are
retained. The main configurations use the PyTorch 2.8 environment, whereas `#0′` requires PyTorch
2.11. `#4` is also measured in `#0′`'s PyTorch 2.11 environment, and direct Decode comparisons with
`#0′` use that same-environment `#4` measurement (Sec. V-A); the [environment guide](environment.md)
records both software setups.

## 3. Setting selection

Hyperparameters are selected on the development sets and applied to evaluation without re-tuning
(Sec. V-A). $N$ is compared with the continuation settings held at their selected values, and
continuation settings are compared at $N = 4$. Each continuation setting is measured on the 123
development frames that need continuation rounds at $N = 4$; frames completed in the initial round
retain their measured times from the $N$ comparison. A continuation-setting mean therefore combines
its measured continuation-frame times with the initial-round frame times from the $N$ comparison,
within each development set.

The selection criterion is the average of the two development sets' mean Decode times, rather than
a frame-count-weighted mean across the two sets. The
[setting-selection discussion](supplement.md#2-setting-selection-on-the-development-set) gives the
1% equivalence rule and the joint draft-tree size/top-$k$ choice.

The datastore's static index is built before execution from all 3,300 development CoCs, including
preceding frames; its run-time index receives completed CoCs from the same clip. Static-index
construction takes 35 ms and is outside the Decode timing boundary; inserting a new CoC into the
run-time index takes a median of 0.03 ms and is included.

## 4. Decode timing boundary

Alpamayo 1.5 runs in BF16 on Jetson AGX Thor, in the 120 W power mode with a fixed CPU clock of
2,601 MHz (Sec. V-A). Decode time is the wall-clock duration of the Decode call with CUDA
synchronization at both boundaries.

| Included in Decode time | Excluded from Decode time |
|---|---|
| Initial-trie construction and verification | Input loading |
| Accepted-path KV transfer into the next round | Prefill, including Vision Encoding |
| Continuation-candidate supply and verification in continuation rounds | Writing the Prefill KV into the fixed buffer |
| FD-DFlash target-feature initialization | One-time static-index construction |
| Insertion of a newly available CoC into the run-time index | Model-weight loading and Flow |

Since FlashDrive's public implementation does not delimit a Decode stage, its measured Decode
interval runs from the end of its Prefill function to completion of the CoC, twice per frame like
`#4`. These Decode measurements are distinct from full-cycle wall-clock measurements in real-time
execution.

## 5. Repetition and statistics

With clocks fixed, each configuration is warmed up once on the first frame (Sec. V-A). Before each
subsequent frame, `#3` and `#4` are each run once to exclude Triton compilation and initial memory
allocation from the measurement. FlashDrive BF16 is warmed up on the first three frames of the
first clip, including compilation.

Each scored frame is timed twice, with the configurations executed in forward and reverse order,
and the frame value is the average of those two timings. Reported mean, p99, and observed maximum
Decode times are computed over these frame values; repeated timings do not add unique frames.

| Comparison | Paper section | Resampling unit and count | Reported interval |
|---|---|---|---|
| Offline paired mean Decode-time difference | Sec. V-A / V-B | Clips, 2,000 resamples | 2.5th–97.5th percentiles, 95% interval |
| Real-time paired event-response difference | Sec. V-D | Clips, 10,000 resamples | 95% interval |
| Mean minADE6 comparison | Sec. V-B | Clips, 10,000 resamples | 95% interval |

Clip resampling accounts for dependence among consecutive frames in the same recording. CoC
preservation is assessed against reference Decode (`K`), with committed-KV equality recorded
separately; [method details](method_details.md#1-reference-execution-and-reference-decode)
distinguish this reference from public Prefill/Flow preservation. The 1,000-frame Decode,
Prefill, and Flow checks compare values (`torch.equal`, `np.array_equal`), which treat +0 and −0
as equal; `scripts/check_raw_bits.py` repeats them on raw bytes in both PyTorch environments, and
every frame matched ([`results/paper/raw_bits`](../results/paper/raw_bits)).

## 6. Real-time execution

Inputs arrive every 0.1 s, each started processing cycle runs to completion, and after completion
the latest waiting frame is processed while the other waiting frames are discarded (Sec. III-C,
Sec. V-A, Sec. V-D). A started cycle completes because whether a newly arrived input contains an
event is known only after processing it; processing all queued inputs would move the processed
input timestamp further into the past.

For a run starting at frame $g_0$, recorded frame $g$ is supplied at $0.1(g - g_0)$ seconds after
the run starts. Each cycle runs input preparation, Prefill including Vision Encoding, Decode, and
Flow for one trajectory, then publishes the trajectory. Input preparation uses images from the last
four recorded time steps, preprocessing, and tokenization. This is open-loop replay of recorded
drives: generated trajectories do not move the vehicle or change subsequent inputs. The closed-loop
crosswalk simulation of paper Sec. V-E is a separate experiment whose simulator is not part of this
repository.

Each event clip is run from five start offsets, beginning 60 frames (6.0 s) before the annotated
event-start frame $F_E$ and running to the clip end. Each configuration therefore has 50 runs
(10 clips × 5 start offsets), and runs of two configurations are paired by clip and start offset.
Initial candidates and the run-time index contain only CoCs from processing completed earlier in
the same run (the history $\mathcal H_i$ of paper Eq. (10)); each run starts with an empty history
and an empty run-time index. Runs of RESPECT (`#5`) record the Flow CUDA Graphs for CoC lengths 8–64
during warm-up, because every input has the same Prefill length, and record a graph for any other
length when it is first needed.

The frame-index difference $d$ is the difference between the input frame of the current cycle and
that of the preceding completed cycle whose CoC is available; its distribution excludes the last
cycle, whose final interval is constrained by the end of the clip. A cycle's duration spans input
preparation through trajectory publication; event response latency additionally reflects when the
event arrives during processing (Sec. III-C, Sec. V-D).

| Metric | Definition |
|---|---|
| Trajectory age | Elapsed time since the input timestamp of the trajectory currently in use |
| Trajectory expiry | Fraction of measured time when that age exceeds the trajectory's 6.4 s prediction horizon |
| Event response latency | Time from arrival of the event-start frame $F_E$ until publication of the first trajectory generated from an input at or after $F_E$ |

A trajectory first appears after input waiting and processing, then remains in use until the next
publication, so its age ranges approximately from one to two cycle times.

## 7. Trajectory evaluation

Minimum average displacement error over six trajectories (`minADE6`) is the smallest mean position
error against 64 recorded future positions (6.4 s), computed across six trajectories generated with
fixed noise seeds (Sec. V-B, Fig. 7). The compared configurations are the public implementation
(`#0`), RESPECT, and FlashDrive BF16 (`#0′`).

For identical inputs, RESPECT's accelerated Prefill and Flow preserve the public stages' outputs
bit for bit, so RESPECT's trajectory error is evaluated using `#4`, which combines public Prefill and
Flow with RESPECT Decode. Each configuration generates six trajectories per frame with six distinct
noise samples held fixed across frames.

`#4` matches reference Decode in CoC and committed KV on all 1,000 frames; that reference matches
`#0`'s CoC on 975 frames and differs on 25. Per-frame absolute `minADE6` differences and differences
between group means are reported separately: among the 25 different-CoC frames, the difference
between mean `minADE6` values of RESPECT and `#0` is below 0.05 m, while the largest per-frame
absolute differences are 0.55 m (event-window) and 0.13 m (nominal-driving). The
[detailed results](../README.md#results) summarize the main metrics, and the
[source map](../REPRODUCE.md#paper-item--source) links each number to its raw file and JSON field.

## 8. Real-time result interpretation

Replacing only baseline Decode with RESPECT Decode (`#4`) shortened per-frame processing time in all
50 runs paired by clip and start offset, but `#4` responded later than `#0` in 11 of the 50 paired
runs (Sec. V-D, Fig. 10). In those runs, `#4` started processing an earlier input just before the
event-start frame $F_E$ arrived, so the event frame had to wait until that cycle finished. This
arrival alignment explains why a shorter cycle time reduces mean response latency without reducing
it in every paired run. After the runs, all 403 frames processed by `#4` were recomputed with
reference Decode, and every CoC matched.

In the PyTorch 2.8 `#0`/`#4` environment, the `#4` cycle and mean event response latency were
2.39 s and 3.81 s; in the PyTorch 2.11 FlashDrive/RESPECT comparison environment, they were 2.38 s
and 3.80 s. Those are separate measurements, and comparisons with FlashDrive and RESPECT (`#5`) use
the `#4` run from their shared PyTorch 2.11 environment. In that environment, adding RESPECT's
output-preserving Prefill and Flow acceleration lowers the median $d$ from 23 to 16 and raises the
cycles completed in the initial round from 23.3% to 30.8%, reducing Decode time as well as the other
stages. The [supplement](supplement.md#7-flashdrive-stage-comparison-and-output-differences)
separately describes the FlashDrive + RESPECT Decode run, which uses FlashDrive's Prefill and Flow
rather than RESPECT's Prefill and Flow acceleration.
