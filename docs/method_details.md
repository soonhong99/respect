# Method details

This document explains the algorithm of paper Sections III and IV and points to the code that
implements each part. Equation, condition, and algorithm numbers follow the paper.
The [supplement](supplement.md) contains the development-set selection and ablations, and
[REPRODUCE.md](../REPRODUCE.md) links each reported number to its raw file.

| Topic | Section |
|---|---|
| Reference execution, its outputs, and the M-RoPE position offset $\delta_i$ | [1](#1-reference-execution-and-reference-decode) |
| Output-preservation condition (Condition 1) | [2](#2-accelerated-execution-and-output-preservation) |
| Rounds, round state, and the pending token | [3](#3-rounds-and-round-state) |
| Initial trie from previous CoCs | [4](#4-initial-trie-from-previous-cocs) |
| Continuation tries from draft and retrieved candidates | [5](#5-continuation-tries-from-draft-and-retrieved-candidates) |
| Decode time | [6](#6-decode-time) |
| Deterministic kernels and the batched-verification condition (Condition 2) | [7](#7-preserving-outputs-in-batched-verification) |
| Pairwise versus logical-order reduction | [8](#8-kernel-reduction-order-comparison) |
| Output-preserving Prefill and Flow | [9](#9-output-preserving-prefill-and-flow) |
| Future work | [10](#10-future-work) |

## 1. Reference execution and reference Decode

The *reference execution* defines the outputs that an accelerated execution must reproduce bit for bit.
It runs the Prefill and Flow of [Alpamayo 1.5](references.md#models-and-data) as released, *public Prefill* and
*public Flow*, because both can be accelerated while reproducing their output bits (Section 9 below).
For Decode, it runs *reference Decode* in place of the public implementation's Decode for two reasons.
First, the public implementation samples CoC tokens by default, and under sampling, speculative decoding preserves the
token distribution rather than the tokens themselves.
Second, Decode generates CoC tokens one at a time, and generating them in fewer sequential steps, as in speculative
decoding, requires processing several tokens together; with the public implementation's default kernels the order of
floating-point additions, and hence the output bits, can then change.
Reference Decode therefore performs greedy token-by-token decoding on deterministic kernels.
For each processed frame $F_i$, given the initial Flow noise $\xi_i$, the reference execution computes (paper Eq. (1)):

$$
(\mathcal K_i^{\mathrm{pre}},\boldsymbol z_{i,1},\boldsymbol\Phi_i^{\mathrm{pre}},\delta_i):=\mathrm{Prefill}(F_i),\quad
(Y_i,\mathcal K_i):=\mathrm{Decode}(\mathcal K_i^{\mathrm{pre}},\boldsymbol z_{i,1},\delta_i),\quad
\tau_i:=\mathrm{Flow}(\mathcal K_i,Y_i,F_i,\delta_i;\xi_i).
$$

Prefill returns the initial KV cache, the Prefill logits from which the first CoC token is
selected, the features used by the draft model, and the position offset
$\delta_i\le 0$, which depends only on the image grids of $F_i$.

Comments in `scripts/check_raw_bits.py` and `baselines/flashdrive/` use the earlier names reference Prefill and
reference Flow for public Prefill and public Flow; the scripts are kept unchanged so that they match the recorded runs.

**M-RoPE and the position offset.** The decoder uses multimodal rotary position embedding
(M-RoPE, [Qwen2-VL](references.md#models-and-data)); the Alpamayo 1.5 backbone uses the
interleaved form of [Qwen3-VL](references.md#models-and-data). The tokens of a camera image share
one temporal index and take row and column indices from the image grid, and every other token
takes the same integer on all three axes. An image advances the *logical position* by its larger
grid dimension rather than by its number of tokens, so the logical position of every token after
the last image of $F_i$, including every CoC token, is its zero-based index in the token sequence
plus $\delta_i$. In `get_rope_index`, the text lengths cancel and
$\delta_i=\sum_m\bigl(\max(H_m,W_m)-H_mW_m\bigr)$ over the images $m$ of $F_i$; with 16 images of
$10\times18$ grids it is $-2{,}592$ on every evaluation frame, whose Prefill length is 3,086.
Alpamayo inserts a camera name and a frame number before each image, so the text tokens between
images have other offsets.

A *forward pass* of the decoder takes a KV cache and input tokens with their logical positions
(the `position_ids` of the decoder body). Reference Decode passes
$|\mathcal K_i^{(k-1)}|+\delta_i$ for the $k$-th CoC token (paper Eq. (3)); in the code, the model
wrapper builds these positions from `rope_deltas` when `position_ids` is omitted
([`sequential.py`](../respect/decoding/sequential.py)). Batched verification passes the positions of
paper Condition 2(b) explicitly (Section 7). Flow reads $\delta_i$ and places its diffusion tokens
after the EOS position found in $Y_i$.

**Reference Decode** runs the decoder on the deterministic kernels (Section 7) and selects each
token with the greedy rule $g$: the CoC token with the highest logit, ties broken by the smallest
token ID (paper Eq. (2)). It stops at EOS or at $L_{\max}=128$ tokens. In the code and raw results
it is `K`. The public implementation (`#0`) decodes token by token with its default kernels,
whose reduction order can change with the number of tokens processed together.

All configurations use the fixed prompt of the public implementation without its optional
navigation text.

## 2. Accelerated execution and output preservation

An accelerated execution replaces one or more stages and keeps the weights, precision, and
execution environment of the reference execution. Condition 1 of the paper requires, for every
processed frame:

- (a) Prefill: the accelerated initial KV cache and Prefill logits are bitwise equal to those of
  public Prefill, and $\widehat\delta_i=\delta_i$;
- (b) Decode: the accelerated Decode returns $(Y_i,\mathcal K_i)$ bitwise for any auxiliary
  information $\mathcal X_i$;
- (c) Flow: with the integration settings of public Flow, the accelerated Flow returns $\tau_i$ bitwise.

RESPECT Decode uses the auxiliary information $\mathcal X_i=(\mathcal H_i,\widehat{\boldsymbol\Phi}_i^{\mathrm{pre}})$:
the history of completed CoCs and the Prefill features. Condition 1 places no
requirement on $\widehat{\boldsymbol\Phi}_i^{\mathrm{pre}}$ because (b) holds for any $\mathcal X_i$.

## 3. Rounds and round state

RESPECT Decode (Algorithm 1) runs an *initial round* ($r=0$) and $J_i\ge0$ *continuation rounds*.
Each round verifies one trie in a single forward pass of the target model. The state at the start
of round $r$ is the committed CoC prefix $Y_{i,r}$, the committed KV cache $\mathcal K_{i,r}$, and the
*pending token* $b_{i,r}$, a token already selected by $g$ whose keys and values are not yet
computed; it is the root of the round's trie. Before the initial round, $b_{i,0}=g(\boldsymbol z_{i,1})$.

Each round runs `Verify`, `AcceptPath`, and the commit of the accepted tokens. `AcceptPath`
follows, from the root, the child whose token equals the token $g$ selects at the current node,
and stops at EOS, at the remaining length budget $L_{\max}-|Y_{i,r}|$, or at a mismatch. After a
mismatch, the token selected at the last accepted node becomes the next pending token
(`correction token` in the code, `respect/decoding/acceptance.py`).

For example, if a candidate is $(u, v, w)$ and the target selects $(u, v, z)$ from the same prefix,
the round commits $u, v$ and holds $z$ as the pending token of the next round.

## 4. Initial trie from previous CoCs

The *history* $\mathcal H_i$ holds the frame index and the CoC generated by the accelerated execution
for every earlier processed frame (paper Eq. (10)). `Recent_N` retrieves the latest $N=4$ entries
(frame index and CoC), and the initial trie is built from them in three steps (Algorithm 1,
lines 1–3; `respect/candidates/history.py`, where `unique_recent` takes the latest entries and
removes duplicates):

1. `Deduplicate` keeps the CoC of the most recent entry for each distinct CoC, forming the
   candidate list $\mathcal U$.
2. `FilterFirst` removes CoCs whose first token differs from $b_{i,0}$, which the Prefill logits
   already fix.
3. `InitialTrie` inserts the remaining CoCs, as generated and including EOS, in increasing
   frame-index order, or leaves only the root if none remains.

The initial trie has no node budget. At $N=4$, initial tries exceeded 64 nodes on 3.3% of frames in
each development set; the KV buffer holds four CoCs of up to 128 tokens (Section 7). Including EOS,
the longest reference CoCs had 55 (event-window) and 48 (nominal-driving) tokens on the scored
evaluation frames, and 80 tokens over all evaluation, preceding, and development frames listed in
[`data/`](../data), well below $L_{\max}=128$.

## 5. Continuation tries from draft and retrieved candidates

**FD-DFlash.** The draft model is FlashDrive's released DFlash checkpoint
(`z-lab/Alpamayo-1.5-10B-DFlash`), used without additional training. It reads the hidden states at
decoder layers 24, 30, 31, 32, and 34 (zero-based, of 36) for the most recent eight tokens, taken
first from Prefill and then from accepted paths. It predicts the next seven positions in parallel
from the pending token and considers the top four tokens at each position; the top-token path is
added first, and the draft tree is expanded by cumulative log-probability to at most 17 nodes
including the root (`draft_tree_nodes = 16` in [`RespectConfig`](../respect/config.py) excludes the root).
The draft model does not process the camera images or read the KV cache, so its inputs affect only
which candidates are proposed.

**Datastore.** A static index of the 3,300 development CoCs, built once before execution, is
combined with a run-time index (`drive index` in the code) that is empty when a run starts and is
updated at the start of Decode of each frame with newly completed CoCs. `Retrieve` looks up the last
two tokens of the committed prefix followed by the pending token, backs off to the pending token
alone if no match exists ([REST](references.md#speculative-decoding-and-retrieval)), ranks the
continuations by their total frequency in both indexes, and prepends the pending token.

**MergeTrie.** Draft candidates come first in proposed order, then retrieved candidates in
descending frequency. Each candidate is truncated to the remaining length budget, duplicates are
dropped, and a candidate is added only if the merged trie stays within $B=64$ nodes; a candidate
that would exceed $B$ is skipped and the next one is still checked. Nodes are placed in insertion
order. The development-set selection of $N$, $B$, the draft-tree size, and top-$k$ is in
[Supplement §2](supplement.md#2-setting-selection-on-the-development-set).

## 6. Decode time

Each round uses one forward pass of the target model, so completing the CoC in fewer rounds
reduces the number of forward passes. With $T^{\mathrm{ver}}_{i,r}$ the duration of the verification
pass of round $r$ and $T^{\mathrm{aux}}_i$ the time outside verification (candidate preparation,
datastore lookup and update, and KV commit), paper Eq. (12) is

$$
T_i^{\mathrm{dec}}=T_i^{\mathrm{aux}}+\sum_{r=0}^{J_i}T^{\mathrm{ver}}_{i,r}.
$$

## 7. Preserving outputs in batched verification

Floating-point addition is not associative, so batched and token-by-token execution with different
reduction orders can differ bitwise; in FP32 with $a=1$ and $b=c=2^{-24}$, $(a+b)+c=1$ whereas
$a+(b+c)=1+2^{-23}$ ([PyTorch and NVIDIA documentation](references.md#numerical-execution-and-memory)).
If two logits differ by less than such a rounding difference, the selected token can change.

RESPECT implements matrix multiplication, RMS normalization, attention, and the vocabulary
projection as deterministic [Triton](references.md#numerical-execution-and-memory) kernels
(`respect/kernels/`) whose reduction order and cast points do not depend on how many tokens are
processed together or where a token lies among them; linear layers use 32-row tiles. The same
kernels run reference Decode and batched verification.

Batched verification stores the KV entries of trie nodes after $\mathcal K_{i,r}$, one slot per node in
insertion order, so a node's visible tokens (Prefill tokens, committed prefix, and the path from the
root) can be separated by masked slots, and sibling nodes share a logical position but occupy
different slots. Attention therefore uses online softmax in FP32
([`respect/kernels/attention.py`](../respect/kernels/attention.py)): it accumulates the Prefill
tokens first, in fixed 128-token tiles, and then the visible CoC tokens one token at a time in
logical order (paper Fig. 3(b)); masked slots contribute exactly zero.

The implementation satisfies Condition 2 of the paper:

- (a) *Deterministic kernels*: every operation uses the reduction order and cast points of
  reference Decode.
- (b) *Logical positions*: a node at depth $h$ gets the logical position
  $|\mathcal K_i^{\mathrm{pre}}|+p_r+h+\delta_i$ ([`verify.py`](../respect/decoding/verify.py):
  depth plus Prefill length plus committed length plus `rope_deltas`).
- (c) *Masking*: masked nodes leave the online-softmax running state bitwise unchanged, and the
  running maximum and normalization sum start at $-\infty$ and zero.
- (d) *Commit integrity*: `Commit` reads all accepted entries before writing them to consecutive
  slots in logical order, and the valid cache length grows by the number of accepted tokens.
- (e) *Capacity*: Prefill length plus committed length plus trie size fits within the allocated KV memory.

For any candidate sources and any $N,B\ge1$, Lemma 1 and Theorem 1 show that under Condition 2 every
round commits reference tokens and their reference KV entries, so RESPECT Decode satisfies Condition 1(b)
with $1\le J_i+1\le L_i$ forward passes. The bitwise checks of Condition 2 (2,838 cases,
including 40 trie layouts of the full model on one input) are in
`results/paper/kernel_conditions/` (`scripts/check_kernel_conditions.py`).

**KV buffer.** [`FixedKVBuffer`](../respect/decoding/kv_buffer.py) allocates its backing storage for
the largest configured capacity and exposes smaller windows of 192, 256, 512, and 1,024 slots beyond
Prefill. [`RespectDecoder`](../respect/decoding/respect.py) selects a window that fits the initial
trie and, for the default 128-token limit and 64-node budget, uses a 192-slot continuation window.

## 8. Kernel reduction-order comparison

Paper Fig. 3 and Sec. V-B place the same 26 attention values in contiguous slots or in scattered
slots (`0–17` and `200–207`), reproducible with
`python scripts/run_kernel_order.py --inputs INPUTS`. Slot-grouped pairwise reduction changed the
attention output by up to $2.44 \times 10^{-4}$, whereas logical-order accumulation gave zero
difference. On the 400 event-window frames, the two schemes produced CoCs differing from reference
Decode on `3/400` and `0/400` frames, respectively. The per-frame log of the earlier pairwise-kernel
run is not part of `results/paper` ([source map](../REPRODUCE.md#paper-item--source)).

This comparison is separate from the three frames on which reference Decode says “Turn left” and
the public implementation `#0` says “Turn right” ([output preservation](supplement.md#4-output-preservation)).

## 9. Output-preserving Prefill and Flow

With RESPECT Decode (`#4`), Prefill and Flow take 85.7% of the mean processing cycle on Thor.
RESPECT (`#5`) applies three optimizations that keep the operations of public Prefill and public Flow
(`respect/system/`):

1. fused element-wise kernels in Prefill and Flow that keep the cast points of the public implementation
   and, containing no reductions, leave its reduction order unchanged;
2. batched vision attention, one attention call for camera images of the same size, each image
   attending only to its own tokens;
3. one recorded CUDA Graph of a Flow integration step, including the fused kernels, for each KV length
   $|\mathcal K_i|$, replayed at every step. Every input has the same Prefill length, so real-time runs
   record the graphs for CoC lengths 8–64 during warm-up and record a graph for any other length when
   it is first needed.

On all 1,000 evaluation frames, the accelerated Prefill matched public Prefill bitwise in the initial
KV cache, the Prefill logits, and the hidden states of every layer, and computed the same $\delta_i$
(`results/paper/prefill_logits/`); under identical inputs the accelerated Flow matched public Flow in the
bits of the FP32 trajectory (Flow outputs float32) (`results/paper/flashdrive_unified/respect.jsonl`). A raw-byte recheck of these
comparisons and of RESPECT Decode against reference Decode matched on every frame
(`results/paper/raw_bits/`).

## 10. Future work

Paper Sec. VI states two directions: reaching a mean per-frame processing time below the 0.1 s
input-frame interval while preserving reference outputs, and evaluating the system in more
closed-loop scenarios using measured processing delays.
