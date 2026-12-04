"""Compare named single-position intermediate FP32 activations, not logits distributions."""
import argparse
from array import array
import math
from pathlib import Path
import re
import sys


def read(path):
    row = array("f")
    size = path.stat().st_size
    if row.itemsize != 4 or not size or size % 4:
        raise ValueError(f"invalid FP32 trace {path}")
    with path.open("rb") as stream:
        row.fromfile(stream, size // 4)
    if sys.byteorder != "little":
        row.byteswap()
    return row


def metrics(a, b):
    if not a or len(a) != len(b):
        raise ValueError("activation width mismatch")
    if any(not math.isfinite(v) for row in (a, b) for v in row):
        raise ValueError("nonfinite activation")
    sq = math.fsum((x-y)**2 for x,y in zip(a,b))
    aa = math.fsum(x*x for x in a)
    bb = math.fsum(y*y for y in b)
    dot = math.fsum(x*y for x,y in zip(a,b))
    return math.sqrt(sq/len(a)), math.sqrt(sq/aa) if aa else (math.inf if sq else 0.), dot/math.sqrt(aa*bb) if aa and bb else None


def order(name):
    if name.startswith("hc_init"):
        return (-1, 0, name)
    if name.startswith("ple_embd"):
        return (1, -2, name)
    if name.startswith("result_norm"):
        return (40, 0, name)
    m = re.match(r"(.+)-(\d+)\.(\d+)\.f32$", name)
    if not m:
        return (41, 0, name)
    kind, layer, occurrence = m.groups()
    phase = {"linear_attn_out":1, "attn_output":1, "ffn_out":3, "l_last":4, "ple_gated_value":-1}.get(kind, 0)
    if kind == "hc_mixed":
        phase = int(occurrence)*2
    return int(layer), phase, name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    r = {p.name:p for p in args.reference.glob("*.f32")}
    c = {p.name:p for p in args.candidate.glob("*.f32")}
    common = sorted(r.keys() & c.keys(), key=order)
    if not common:
        parser.error("no matching trace tensors")
    print(f"Matched {len(common)} tensors; reference-only {len(r.keys()-c.keys())}; candidate-only {len(c.keys()-r.keys())}")
    if r.keys()-c.keys():
        print("Reference-only:", ", ".join(sorted(r.keys()-c.keys())))
    if c.keys()-r.keys():
        print("Candidate-only:", ", ".join(sorted(c.keys()-r.keys())))
    first = None
    for name in common:
        a,b = read(r[name]),read(c[name])
        rmse,rel,cos = metrics(a,b)
        print(f"{name:32s} n={len(a):5d} RMSE={rmse:.7g} relative={rel:.7g} cosine={cos}")
        if first is None and rel>0.01:
            first=name
    print("First relative L2 error > 1% (diagnostic only):", first or "none")


if __name__ == "__main__":
    main()
