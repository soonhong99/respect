#!/usr/bin/env python3
"""Raw-bit re-check of the 1,000-frame output-preservation claims (paper Sec. IV-E, V-B, VI).

The original checks compared values (torch.equal / np.array_equal), which treat +0 and -0 as
equal. This script repeats the same comparisons on the same 1,000 scored evaluation frames and
compares the raw bytes (uint8 view, same dtype and shape), and also records the value comparison.

Part "full" (PyTorch 2.11 environment of the Prefill/Flow checks):
  Prefill   reference Prefill (autocast) vs output-preserving Prefill (prefill_fast, autocast off):
            logits[0], scores[0], first token, KV of every layer, hidden states of every layer, delta_i
  Decode    reference Decode (K) vs RESPECT Decode (#4), deterministic kernels, d=1 candidates:
            tokens, valid KV length, committed KV of every layer over the valid range
  Flow      reference Flow (public trajectory()) vs FlowGraph on K's cache and tokens, seed 0:
            FP32-converted trajectory bytes
Part "decode" (PyTorch 2.8 environment of run_main.py): Decode only, as above.

Fixed before the run: frames = all scored frames of data/event.jsonl and data/general.jsonl;
a claim holds iff every raw_* field is true on all 1,000 frames. A frame that differs is recorded,
not re-run. Output: <out>/rows.jsonl, <out>/summary.json, <out>/contract.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from respect.alpamayo.flow import trajectory  # noqa: E402
from respect.alpamayo.model import first_token, load_target, make_inputs, prefill, prompt_length  # noqa: E402
from respect.candidates.datastore import Datastore  # noqa: E402
from respect.candidates.fd_dflash import find_snapshot, load_fd_dflash  # noqa: E402
from respect.config import RespectConfig  # noqa: E402
from respect.decoding.kv_buffer import FixedKVBuffer  # noqa: E402
from respect.decoding.respect import FrameState, RespectDecoder  # noqa: E402
from respect.decoding.sequential import clone_cache, sequential  # noqa: E402
from respect.eval.dataset import input_path, iterate, load_frames, static_sequences, view  # noqa: E402
from respect.kernels import patch as kernels  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(REPO / "data"))
ap.add_argument("--inputs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--part", choices=("full", "decode"), required=True)
ap.add_argument("--smoke", action="store_true", help="first four scored frames of the first event and general clip")
args = ap.parse_args()
DATA, INPUTS, OUT = Path(args.data), Path(args.inputs), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
PFX = "smoke_" if args.smoke else ""
FULL = args.part == "full"
FLOW_SEED = 0

SETS = {s: load_frames(DATA / f"{s}.jsonl") for s in ("event", "general")}
PLAN = []
for s in ("event", "general"):
    clips = [(c, sc) for c, _h, sc in iterate(SETS[s], s)]
    if args.smoke:
        clips = clips[:1]
    for c, sc in clips:
        PLAN += [(s, c, f) for f in (sc[:4] if args.smoke else sc)]


def sync():
    torch.cuda.synchronize()


def raw_eq(x, y) -> bool:
    return bool(x.shape == y.shape and x.dtype == y.dtype and
                torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)))


def cmp(pairs):
    """(raw-equal on all pairs, value-equal on all pairs, number of elements equal in value but not in bits)."""
    raw = val = True
    zero_sign = 0
    for x, y in pairs:
        r = raw_eq(x, y)
        v = bool(x.shape == y.shape and torch.equal(x, y))
        raw &= r
        val &= v
        if v and not r:
            w = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]
            zero_sign += int((x.contiguous().view(w) != y.contiguous().view(w)).sum().item())
    return raw, val, zero_sign


cfg = RespectConfig()
target = load_target("nvidia/Alpamayo-1.5-10B", local_files_only=True)
model = target.model
par = next(model.parameters())
draft, mask_emb = load_fd_dflash(find_snapshot(), par.dtype, par.device)
static = Datastore(static_sequences(DATA), gmax=cfg.datastore_key_len)
if FULL:
    from respect.system.flow_graph import FlowGraph
    from respect.system.fused import prefill_fast

me = Path(__file__).read_bytes()
(OUT / f"{PFX}contract.json").write_text(json.dumps(dict(
    part=args.part, frames=len(PLAN), torch=torch.__version__, device=torch.cuda.get_device_name(0),
    script_sha256=hashlib.sha256(me).hexdigest(), argv=sys.argv, flow_seed=FLOW_SEED, config=cfg.__dict__,
    code_sha256={str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted((REPO / "respect").rglob("*.py"))},
    started=time.strftime("%Y-%m-%d %H:%M:%S")), indent=2))


def run_prefill(prepared, **kw):
    vlm = model.vlm.model
    vlm.rope_deltas = None
    out = prefill(target, prepared, **kw)
    return out, vlm.rope_deltas.detach().clone()


fpath = OUT / f"{PFX}rows.jsonl"
done = set()
if fpath.exists():
    done = {(json.loads(l)["clip_id"], json.loads(l)["frame_idx"]) for l in fpath.read_text().splitlines()}
buf = dec = None
flows = {}
t0 = time.perf_counter()
with fpath.open("a") as fp:
    for n, (s, cid, f) in enumerate(PLAN):
        if (cid, f.frame_idx) in done:
            continue
        inp = torch.load(input_path(INPUTS, cid, f.frame_idx), weights_only=False)
        prepared, raw = make_inputs(target, inp)
        pf, da = run_prefill(prepared)
        PL = prompt_length(pf)
        row = dict(set=s, clip_id=cid, frame_idx=f.frame_idx, prefill_len=PL)
        if FULL:
            with prefill_fast():
                pff, db = run_prefill(prepared, autocast=False)
            for name, pairs in (
                    ("logits", [(pf.logits[0], pff.logits[0])]),
                    ("scores", [(pf.scores[0], pff.scores[0])]),
                    ("first_token", [(pf.sequences, pff.sequences)]),
                    ("prefill_kv", [t for a, b in zip(pf.past_key_values.layers, pff.past_key_values.layers)
                                    for t in ((a.keys, b.keys), (a.values, b.values))]),
                    ("hidden", list(zip(pf.hidden_states[0], pff.hidden_states[0]))),
                    ("delta", [(da, db)])):
                r, v, z = cmp(pairs)
                row.update({f"raw_{name}": r, f"val_{name}": v, f"zsign_{name}": z})
            row["n_hidden"] = [len(pf.hidden_states[0]), len(pff.hidden_states[0])]
            del pff
        if buf is None:
            buf = FixedKVBuffer(PL, cfg.buffer_capacities)
            dec = RespectDecoder(target, buf, cfg, draft, mask_emb)
        assert buf.PL == PL
        buf.allocate(pf.past_key_values)
        buf.write_prefill(pf.past_key_values)
        fs = FrameState(prepared, pf, PL, first_token(pf, PL), f.max_new_tokens)
        v1 = view(SETS[s], cid, f.frame_idx, cfg.num_prev_frames, target.eos)
        kernels.install(model, PL)
        try:
            k, kc = sequential(model, clone_cache(pf.past_key_values), fs.first_token, PL, target.eos,
                               target.offset, target.size, fs.max_tokens)
            k = [int(x) for x in k]
            t4 = [int(x) for x in dec.decode(fs, v1.candidates, static.with_drive(v1.drive_base),
                                             use_draft=True, new_coc=v1.newest).tokens]
            Lk, L4 = int(kc.get_seq_length()), PL + len(t4)
            L = min(Lk, L4)
            r, v, z = cmp([t for i in range(len(kc.layers)) for t in (
                (kc.layers[i].keys[..., :L, :], buf.base_k[i][..., :L, :]),
                (kc.layers[i].values[..., :L, :], buf.base_v[i][..., :L, :]))])
        finally:
            kernels.uninstall(model)
        row.update(tokens_equal=(k == t4), kv_len_equal=(Lk == L4), kv_len=Lk, n_tokens=len(k),
                   raw_decode_kv=r, val_decode_kv=v, zsign_decode_kv=z)
        if FULL:
            if PL not in flows:
                flows[PL] = FlowGraph(model, target.eos, PL, pf.past_key_values.layers, cfg.max_new_tokens)
            pg = np.ascontiguousarray(flows[PL](prepared, raw, kc, k, FLOW_SEED, in_run=False))
            pe = np.ascontiguousarray(np.asarray(trajectory(model, prepared, raw, clone_cache(kc), k, target.eos,
                                                            FLOW_SEED)[0]).reshape(64, 3))
            a32, b32 = pe.astype(np.float32), pg.astype(np.float32)
            row.update(flow_dtypes=[str(pe.dtype), str(pg.dtype)],
                       raw_flow=bool(a32.shape == b32.shape and a32.tobytes() == b32.tobytes()),
                       val_flow=bool(np.array_equal(a32, b32)),
                       zsign_flow=int((a32.view(np.uint32) != b32.view(np.uint32)).sum()) if np.array_equal(a32, b32) else 0)
        fp.write(json.dumps(row) + "\n")
        fp.flush()
        bad = [x for x in row if x.startswith("raw_") and not row[x]] + ([] if row["tokens_equal"] else ["tokens"])
        print("%4d/%d %s %s f%d  %s  (%.1f min)" % (n + 1, len(PLAN), s, cid[:8], f.frame_idx,
              "ALL RAW EQUAL" if not bad else "DIFF " + ",".join(bad), (time.perf_counter() - t0) / 60), flush=True)
        del pf, kc, prepared, raw, inp

rows = [json.loads(l) for l in fpath.read_text().splitlines()]
keys = sorted({x for r in rows for x in r if x.startswith(("raw_", "val_")) or x in ("tokens_equal", "kv_len_equal")})
summary = {s: dict(n=sum(r["set"] == s for r in rows), **{x: sum(bool(r.get(x)) for r in rows if r["set"] == s) for x in keys},
                   zsign_total=sum(v for r in rows if r["set"] == s for x, v in r.items() if x.startswith("zsign_")))
           for s in ("event", "general")}
summary["all_raw_equal"] = all(all(r[x] for x in r if x.startswith("raw_")) and r["tokens_equal"] and r["kv_len_equal"]
                               for r in rows)
summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
(OUT / f"{PFX}summary.json").write_text(json.dumps(summary, indent=2))
print("SUMMARY", json.dumps(summary), flush=True)
