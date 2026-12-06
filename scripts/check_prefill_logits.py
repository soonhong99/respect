#!/usr/bin/env python3
"""Output-preserving Prefill check including the Prefill logits (Condition 1(a), Sec. III-B2; Secs. IV-E, V-B).

For every scored evaluation frame (400 event-window + 600 nominal-driving), runs the public
Prefill (autocast on) and the bit-exact Prefill (``respect.system.fused.prefill_fast``,
autocast off) on the same input and records whether the following are bitwise equal:

  logits_equal        raw first-step logits (generate ``output.logits[0]``)
  scores_equal        processed first-step scores (``output.scores[0]``)
  kv_equal            Prefill KV cache, every layer
  first_token_equal   first CoC token
  hidden_equal        hidden states of every layer
  delta_equal         position offset delta_i (M-RoPE ``rope_deltas``) computed by each Prefill

If the logits differ on a frame, the number of differing entries, the largest absolute
difference, and whether the masked argmax agrees are also recorded.
Condition 1(a) holds on the evaluation frames iff logits_equal, kv_equal, and delta_equal hold on all of them.

Output: <out>/rows.jsonl, <out>/summary.json
Usage:  python scripts/check_prefill_logits.py --inputs INPUTS --out runs/prefill_logits [--smoke]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from respect.alpamayo.model import load_target, make_inputs, prefill  # noqa: E402
from respect.decoding.acceptance import mask_action_vocab  # noqa: E402
from respect.eval.dataset import input_path, iterate, load_frames  # noqa: E402
from respect.system.fused import prefill_fast  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(REPO / "data"))
ap.add_argument("--inputs", required=True, help="evaluation inputs (<clip_id>_<frame:04d>.pt), as for run_main.py")
ap.add_argument("--out", required=True)
ap.add_argument("--smoke", action="store_true", help="first four scored frames of the first event and general clip")
args = ap.parse_args()
DATA, INPUTS, OUT = Path(args.data), Path(args.inputs), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
PFX = "smoke_" if args.smoke else ""

SETS = {s: load_frames(DATA / f"{s}.jsonl") for s in ("event", "general")}
PLAN = []
for s in ("event", "general"):
    clips = [(c, sc) for c, _h, sc in iterate(SETS[s], s)]
    if args.smoke:
        clips = clips[:1]
    for c, sc in clips:
        PLAN += [(s, c, f.frame_idx) for f in (sc[:4] if args.smoke else sc)]

target = load_target()


def eq_cache(a, b):
    return all(torch.equal(x.keys, y.keys) and torch.equal(x.values, y.values) for x, y in zip(a.layers, b.layers))


def eq_hidden(a, b):
    ha, hb = a.hidden_states[0], b.hidden_states[0]
    return len(ha) == len(hb) and all(torch.equal(x, y) for x, y in zip(ha, hb))


def load_inp(cid, g):
    return torch.load(input_path(INPUTS, cid, g), weights_only=False)


def sync():
    torch.cuda.synchronize()


def run_prefill(**kw):
    """Prefill with the cached offset cleared first, so the offset read back is this call's."""
    vlm = target.model.vlm.model
    vlm.rope_deltas = None
    out = prefill(target, prepared, **kw)
    return out, vlm.rope_deltas.detach().clone()


keys = ("logits_equal", "scores_equal", "kv_equal", "first_token_equal", "hidden_equal", "delta_equal")
t0 = time.perf_counter()
rows = []
with (OUT / f"{PFX}rows.jsonl").open("w") as fp:
    for k, (s, cid, g) in enumerate(PLAN):
        prepared, _raw = make_inputs(target, load_inp(cid, g))
        sync(); ta = time.perf_counter()
        pf, da = run_prefill()
        sync(); tb = time.perf_counter()
        with prefill_fast():
            pff, db = run_prefill(autocast=False)
        sync(); tc = time.perf_counter()
        la, lb = pf.logits[0], pff.logits[0]
        row = dict(set=s, clip_id=cid, frame_idx=g, logits_equal=bool(torch.equal(la, lb)),
                   logits_dtype=str(la.dtype), logits_shape=list(la.shape),
                   scores_equal=bool(torch.equal(pf.scores[0], pff.scores[0])),
                   kv_equal=eq_cache(pf.past_key_values, pff.past_key_values),
                   first_token_equal=bool(torch.equal(pf.sequences, pff.sequences)),
                   hidden_equal=eq_hidden(pf, pff),
                   delta_equal=bool(torch.equal(da, db)), delta=da.flatten().tolist(),
                   prefill_ms=round((tb - ta) * 1000, 3), prefill_fast_ms=round((tc - tb) * 1000, 3))
        if not row["logits_equal"]:
            ma = mask_action_vocab(la, target.offset, target.size).argmax(-1)
            mb = mask_action_vocab(lb, target.offset, target.size).argmax(-1)
            row.update(n_diff=int((la != lb).sum().item()),
                       max_abs_diff=float((la.float() - lb.float()).abs().max().item()),
                       masked_argmax_equal=bool(torch.equal(ma, mb)))
        rows.append(row)
        fp.write(json.dumps(row) + "\n"); fp.flush()
        print("%4d/%d %s %s f%d %s (%.1f min)" % (k + 1, len(PLAN), s, cid[:8], g,
              " ".join(f"{x}={row[x]}" for x in keys), (time.perf_counter() - t0) / 60), flush=True)
        del pf, pff

summary = {s: dict(n=sum(r["set"] == s for r in rows),
                   **{x: sum(r[x] for r in rows if r["set"] == s) for x in keys}) for s in ("event", "general")}
summary["condition_2a_holds"] = all(r["logits_equal"] and r["kv_equal"] and r["delta_equal"] for r in rows)
(OUT / f"{PFX}summary.json").write_text(json.dumps(summary, indent=2))
print("SUMMARY", json.dumps(summary), flush=True)
