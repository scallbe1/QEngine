"""Compare complete little-endian FP32 vocabulary logits traces.

Both runs must use the same GGUF weights, token IDs, context and cache
precision. This reports numerical differences; it is not a quality benchmark.
"""
import argparse
from array import array
import heapq
import json
import math
from pathlib import Path
import sys


def top_indices(values, k):
    return heapq.nlargest(k, range(len(values)), key=lambda i: (values[i], -i))


def metrics(reference, candidate, k):
    if not reference or len(reference) != len(candidate) or not 1 <= k <= len(reference):
        raise ValueError("invalid logits dimensions")
    if any(not math.isfinite(v) for values in (reference, candidate) for v in values):
        raise ValueError("nonfinite logits")
    n = len(reference)
    delta = [a - b for a, b in zip(reference, candidate)]
    rm = math.fsum(reference) / n
    cm = math.fsum(candidate) / n
    rc = [x - rm for x in reference]
    cc = [x - cm for x in candidate]
    norm = math.sqrt(math.fsum(x*x for x in rc) * math.fsum(x*x for x in cc))
    cosine = math.fsum(a*b for a, b in zip(rc, cc)) / norm if norm else (1.0 if rc == cc else None)
    rmax, cmax = max(reference), max(candidate)
    rp = [math.exp(x - rmax) for x in reference]
    rz = math.fsum(rp)
    cz = math.fsum(math.exp(x - cmax) for x in candidate)
    log_z_diff = cmax + math.log(cz) - rmax - math.log(rz)
    kl = max(0.0, math.fsum(w * (d + log_z_diff) for w, d in zip(rp, delta)) / rz)
    rt, ct = top_indices(reference, k), top_indices(candidate, k)
    return {
        "reference_top1": rt[0], "candidate_top1": ct[0],
        "top1_match": rt[0] == ct[0],
        "top_k_overlap": len(set(rt) & set(ct)) / k,
        "rmse": math.sqrt(math.fsum(d*d for d in delta) / n),
        "mean_bias_reference_minus_candidate": math.fsum(delta) / n,
        "max_abs_error": max(abs(d) for d in delta),
        "centered_cosine": cosine, "kl_reference_to_candidate": kl,
        "reference_top_k": rt, "candidate_top_k": ct,
    }


def read_row(stream, vocab):
    row = array("f")
    if row.itemsize != 4:
        raise RuntimeError("platform does not use 32-bit float array")
    row.fromfile(stream, vocab)
    if sys.byteorder != "little":
        row.byteswap()
    return row


def compare(reference, candidate, vocab=248320, k=10):
    if not 1 <= k <= vocab <= 1048576:
        raise ValueError("invalid vocabulary or top-k")
    reference, candidate = Path(reference), Path(candidate)
    rb, cb = reference.stat().st_size, candidate.stat().st_size
    stride = vocab * 4
    if not rb or rb != cb or rb % stride:
        raise ValueError("trace sizes differ or contain incomplete vocabulary rows")
    rows = []
    with reference.open("rb") as r, candidate.open("rb") as c:
        for i in range(rb // stride):
            rows.append(dict(position=i, **metrics(read_row(r, vocab), read_row(c, vocab), k)))
    return {"vocab": vocab, "top_k": k, "row_count": len(rows),
            "top1_agreement": sum(r["top1_match"] for r in rows) / len(rows),
            "mean_top_k_overlap": math.fsum(r["top_k_overlap"] for r in rows) / len(rows),
            "mean_kl": math.fsum(r["kl_reference_to_candidate"] for r in rows) / len(rows),
            "max_kl": max(r["kl_reference_to_candidate"] for r in rows),
            "max_rmse": max(r["rmse"] for r in rows), "rows": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--vocab", type=int, default=248320)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--output", type=Path)
    p.add_argument("--max-kl", type=float, help="optional maximum per-token KL gate")
    p.add_argument("--min-top1", type=float, help="optional minimum top-1 agreement gate")
    args = p.parse_args()
    if args.max_kl is not None and (not math.isfinite(args.max_kl) or args.max_kl < 0):
        p.error("max-kl must be finite and nonnegative")
    if args.min_top1 is not None and not 0 <= args.min_top1 <= 1:
        p.error("min-top1 must be in [0,1]")
    report = compare(args.reference, args.candidate, args.vocab, args.top_k)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    for row in report["rows"]:
        print(f"pos={row['position']} ref={row['reference_top1']} candidate={row['candidate_top1']} "
              f"KL={row['kl_reference_to_candidate']:.6g} RMSE={row['rmse']:.6g} "
              f"top-{args.top_k} overlap={row['top_k_overlap']:.1%}")
    print(f"Top-1 agreement {report['top1_agreement']:.1%}; "
          f"mean KL {report['mean_kl']:.6g}; max KL {report['max_kl']:.6g}")
    return int((args.max_kl is not None and report["max_kl"] > args.max_kl)
               or (args.min_top1 is not None and report["top1_agreement"] < args.min_top1))


if __name__ == "__main__":
    raise SystemExit(main())
