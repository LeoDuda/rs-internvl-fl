"""
Merge several LoRA adapter checkpoints (e.g. four per-task models) into ONE adapter
that run_heldout_eval.py can load directly.

Input/output format: torch files holding {"model": state_dict} -- the format of both
FL_global_model_round-NNN.pt and centralized_model_<task>.pt. All inputs must share
the same key names and shapes (merge FL with FL, or centralized with centralized).

Methods
-------
avg   Average every tensor separately (LoRA A's, LoRA B's, projections): the
      "naive" FedAvg rule, avg(B)*avg(A). Output rank = input rank.

svd   Merge the actual LoRA updates: dW = scale * sum_k w_k * B_k A_k, then
      re-factorize to --rank with a truncated SVD (HLoRA-style). With
      --rank = n_inputs * input_rank (e.g. 4 x 8 = 32) nothing is truncated, so
      the merged adapter reproduces dW exactly. B and A each get sqrt(S).

      --scale controls task strength: 1.0 (default) = AVERAGE of the task updates
      (each task at 1/N strength); N = SUM of the updates (task arithmetic, each
      task at full strength, more interference). Values in between are common.

LoRA scaling: the model applies (alpha / r) * B A with alpha fixed at 32. If the
output rank differs from the input rank, B is rescaled by r_out / r_in so the
effective update is unchanged.

Non-LoRA tensors (the S1/S2 projections, saved via modules_to_save) are full
weights, not deltas. --projections avg averages them; --projections <index>
copies them from one input (0-based). The script prints the cosine similarity
between the inputs' projections: if it is low, the runs started from different
random inits and averaging them is not meaningful -- pick one instead.

Examples (CPU is enough):
    python src/merge_adapters.py --method avg \
        --inputs bin.pt mcq.pt cap.pt bbox.pt --names binary,mcq,captioning,bbox \
        --out merged_avg.pt
    python src/merge_adapters.py --method svd --rank 32 --scale 1.0 \
        --inputs bin.pt mcq.pt cap.pt bbox.pt --out merged_svd_r32_avg.pt
"""

from __future__ import annotations

import argparse
import math
from collections import OrderedDict

import numpy as np

LORA_A, LORA_B = ".lora_A.", ".lora_B."


# ----------------------------------------------------------------------------- math
def lora_pairs(keys):
    """Return {base_key: (a_key, b_key)} for every LoRA factor pair."""
    pairs: dict[str, dict[str, str]] = {}
    for k in keys:
        if LORA_A in k:
            pairs.setdefault(k.replace(LORA_A, ".", 1), {})["a"] = k
        elif LORA_B in k:
            pairs.setdefault(k.replace(LORA_B, ".", 1), {})["b"] = k
    missing = [b for b, v in pairs.items() if "a" not in v or "b" not in v]
    if missing:
        raise ValueError(f"Unpaired LoRA factors, e.g. {missing[:3]}")
    return {b: (v["a"], v["b"]) for b, v in sorted(pairs.items())}


def merge_avg(Bs, As, w):
    """Naive factor averaging: (sum w B, sum w A)."""
    B = sum(wk * b for wk, b in zip(w, Bs))
    A = sum(wk * a for wk, a in zip(w, As))
    return B, A


def merge_svd(Bs, As, w, scale, r_out, r_in):
    """Truncated-SVD factorization of scale * sum_k w_k B_k A_k.

    Returns (B', A', energy_kept, norm_dW) such that
    (alpha/r_out) B'A' == (alpha/r_in) * best-rank-r_out(scale * sum w B A).
    """
    left = np.concatenate([wk * b for wk, b in zip(w, Bs)], axis=1)      # (out, N*r)
    right = np.concatenate(As, axis=0)                                    # (N*r, in)
    ql, rl = np.linalg.qr(left)
    qr_, rr = np.linalg.qr(right.T)
    u, s, vh = np.linalg.svd(rl @ rr.T, full_matrices=False)
    s = s * scale
    k = min(r_out, s.shape[0])
    total = float((s ** 2).sum())
    energy = float((s[:k] ** 2).sum()) / total if total > 0 else 1.0
    B = np.zeros((left.shape[0], r_out), dtype=np.float64)
    A = np.zeros((r_out, right.shape[1]), dtype=np.float64)
    root = np.sqrt(s[:k])
    B[:, :k] = (ql @ u[:, :k]) * root
    A[:k, :] = root[:, None] * (vh[:k, :] @ qr_.T)
    B *= r_out / r_in                       # keep (alpha/r) * B A unchanged
    return B, A, energy, math.sqrt(total)


def cosine(x, y):
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    return float(x.ravel() @ y.ravel() / (nx * ny)) if nx > 0 and ny > 0 else float("nan")


def merge_states(states, names, method, w, scale=1.0, r_out=None, projections="avg", log=print):
    """Merge a list of {key: np.ndarray} adapter states. Returns OrderedDict of np arrays."""
    keys = list(states[0].keys())
    for n, st in zip(names, states):
        if set(st.keys()) != set(keys):
            diff = set(st.keys()) ^ set(keys)
            raise ValueError(f"Key mismatch between '{names[0]}' and '{n}', e.g. {sorted(diff)[:3]}")
        for k in keys:
            if st[k].shape != states[0][k].shape:
                raise ValueError(f"Shape mismatch for {k}: {st[k].shape} vs {states[0][k].shape}")
    pairs = lora_pairs(keys)
    lora_keys = {k for ab in pairs.values() for k in ab}
    other = [k for k in keys if k not in lora_keys]
    ranks = {states[0][a].shape[0] for a, _ in pairs.values()}
    if len(ranks) != 1:
        raise ValueError(f"Non-uniform input LoRA rank: {sorted(ranks)}")
    r_in = ranks.pop()
    if method == "avg":
        r_out = r_in
    elif r_out is None:
        r_out = r_in
    log(f"[merge] inputs={names} method={method} weights={np.round(w, 4).tolist()} "
        f"lora_pairs={len(pairs)} other_tensors={len(other)} rank {r_in} -> {r_out}"
        + (f" scale={scale}" if method == "svd" else ""))

    # Diagnostic: did the inputs start from the same LoRA init? A barely moves from
    # its random init during LoRA training, so cosine(A_i, A_j) ~ 1 means a shared
    # init and ~ 0 means different random inits (then --method avg is meaningless,
    # because averaging B's trained against unrelated A's mixes incompatible factors;
    # --method svd is unaffected since it merges the products B_k A_k).
    if len(states) > 1:
        a_cos = []
        for a_key, b_key in pairs.values():
            if not any(np.any(st[b_key]) for st in states):
                continue  # frozen / never-trained adapter
            for i in range(len(states)):
                for j in range(i + 1, len(states)):
                    a_cos.append(cosine(states[i][a_key], states[j][a_key]))
        if a_cos:
            log(f"[merge] LoRA A pairwise cosine across inputs (trained layers): "
                f"min {np.nanmin(a_cos):.3f} mean {np.nanmean(a_cos):.3f} "
                f"(~1 = shared init, ~0 = different inits -> use --method svd)")

    out: "OrderedDict[str, np.ndarray]" = OrderedDict()
    energies, weights_e = [], []
    for base, (a_key, b_key) in pairs.items():
        Bs = [st[b_key].astype(np.float64) for st in states]
        As = [st[a_key].astype(np.float64) for st in states]
        if method == "avg":
            B, A = merge_avg(Bs, As, w)
        else:
            B, A, e, nrm = merge_svd(Bs, As, w, scale, r_out, r_in)
            if nrm > 0:
                energies.append(e)
                weights_e.append(nrm)
        out[a_key], out[b_key] = A.astype(np.float32), B.astype(np.float32)
    if method == "svd" and energies:
        log(f"[merge] SVD energy kept at rank {r_out}: mean {np.mean(energies):.3f}, "
            f"min {np.min(energies):.3f} (over {len(energies)} non-zero updates; 1.000 = exact)")

    # Non-LoRA tensors (S1/S2 projections)
    for k in other:
        arrs = [st[k].astype(np.float64) for st in states]
        if len(arrs) > 1:
            sims = [cosine(arrs[i], arrs[j]) for i in range(len(arrs)) for j in range(i + 1, len(arrs))]
            label = next((part for part in k.split(".") if "projection" in part), k)
            log(f"[merge] {label} ({k.rsplit('.', 1)[-1]}) pairwise cosine across inputs: "
                f"min {np.nanmin(sims):.3f} mean {np.nanmean(sims):.3f}")
        if projections == "avg":
            out[k] = sum(wk * a for wk, a in zip(w, arrs)).astype(np.float32)
        else:
            out[k] = arrs[int(projections)].astype(np.float32)
    # keep original key order
    return OrderedDict((k, out[k]) for k in keys)


# ----------------------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description="Merge LoRA adapter checkpoints into one adapter.")
    p.add_argument("--inputs", nargs="+", required=True, help="Checkpoint files ({'model': state_dict}).")
    p.add_argument("--names", type=str, default=None, help="Comma-separated labels for logging.")
    p.add_argument("--method", choices=("avg", "svd"), default="svd")
    p.add_argument("--rank", type=int, default=None,
                   help="svd only: output LoRA rank (default = input rank). n_inputs*input_rank is lossless.")
    p.add_argument("--scale", type=float, default=1.0,
                   help="svd only: multiplier on the weighted AVERAGE of updates (1 = average, N = sum).")
    p.add_argument("--weights", type=str, default=None,
                   help="Comma-separated per-input weights (normalized to sum 1). Default: equal.")
    p.add_argument("--projections", type=str, default="avg",
                   help="'avg' or a 0-based input index to copy the non-LoRA tensors (S1/S2 projections) from.")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import torch

    names = args.names.split(",") if args.names else [f"in{i}" for i in range(len(args.inputs))]
    if len(names) != len(args.inputs):
        raise ValueError("--names must have one entry per input.")
    w = np.ones(len(args.inputs)) if not args.weights else np.array([float(x) for x in args.weights.split(",")])
    if len(w) != len(args.inputs):
        raise ValueError("--weights must have one entry per input.")
    w = w / w.sum()
    if args.projections != "avg" and not (0 <= int(args.projections) < len(args.inputs)):
        raise ValueError("--projections must be 'avg' or a valid input index.")

    states, dtypes = [], {}
    for path in args.inputs:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        states.append({k: v.detach().float().numpy() for k, v in sd.items()})
        dtypes = {k: v.dtype for k, v in sd.items()}
        print(f"[merge] loaded {path}: {len(sd)} tensors")

    merged = merge_states(states, names, args.method, w, scale=args.scale,
                          r_out=args.rank, projections=args.projections)
    out = OrderedDict((k, torch.from_numpy(v).to(dtypes[k])) for k, v in merged.items())
    torch.save({"model": out, "merge_info": vars(args)}, args.out)
    print(f"[merge] wrote {args.out}")


if __name__ == "__main__":
    main()
