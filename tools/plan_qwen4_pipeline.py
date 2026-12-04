"""Plan contiguous Qwen4 pipeline placement from audited original tensor bytes.

No CUDA or allocation. Every tensor must be assigned by an explicit prefix
rule or a trunk layer prefix; unknown tensors fail closed.
"""
import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

LAYERS = 40
MAX_CONTEXT = 1048576
GIB = 1 << 30


def plan(inventory, rules, capacities, reserves, host_budget, context, kv_bytes):
    if not 1 <= len(capacities) <= 4 or len(reserves) != len(capacities):
        raise ValueError("provide one to four GPU capacities and matching reserves")
    if any(type(c) is not int or type(r) is not int or not 0 <= r < c
           for c, r in zip(capacities, reserves)):
        raise ValueError("invalid GPU capacities or reserves")
    if type(host_budget) is not int or host_budget < 0:
        raise ValueError("invalid host budget")
    if not 1 <= context <= MAX_CONTEXT or kv_bytes not in (1, 2):
        raise ValueError("invalid context or raw KV element width")
    if inventory.get("mismatches") or inventory.get("quantization_config"):
        raise ValueError("checkpoint audit reports mismatch or quantization")
    tensors = inventory["tensors"]
    if not isinstance(tensors, dict) or not tensors:
        raise ValueError("empty tensor inventory")
    if inventory.get("tensor_count") != len(tensors):
        raise ValueError("inventory tensor count mismatch")
    layer_prefix = rules["layer_prefix"]
    if not isinstance(layer_prefix, str) or not layer_prefix.endswith("."):
        raise ValueError("layer_prefix must end in a dot")
    n = len(capacities)
    prefixes = rules.get("rules", [])
    seen = set()
    for rule in prefixes:
        prefix, target = rule["prefix"], rule["target"]
        if not isinstance(prefix, str) or not prefix or prefix in seen:
            raise ValueError("empty or duplicate rule prefix")
        seen.add(prefix)
        if target not in ("host", "first", "last", "deferred") and target not in [
                f"gpu:{i}" for i in range(n)]:
            raise ValueError(f"unknown placement target: {target}")
    layer_sizes = [0] * LAYERS
    layer_names = [[] for _ in range(LAYERS)]
    fixed = [0] * n
    fixed_names = [[] for _ in range(n)]
    host, deferred = {}, {}
    unknown = []
    matched_rules = set()
    total = 0
    for name, tensor in sorted(tensors.items()):
        size = tensor["bytes"]
        if type(size) is not int or size <= 0:
            raise ValueError(f"{name}: invalid tensor bytes")
        total += size
        matches = [r for r in prefixes if name.startswith(r["prefix"])]
        if len(matches) > 1:
            raise ValueError(f"{name}: ambiguous placement rules")
        if matches:
            rule = matches[0]
            matched_rules.add(rule["prefix"])
            target = rule["target"]
            if target == "host":
                host[name] = size
            elif target == "deferred":
                deferred[name] = size
            else:
                i = 0 if target == "first" else n - 1 if target == "last" else int(target[4:])
                fixed[i] += size
                fixed_names[i].append(name)
        elif name.startswith(layer_prefix):
            layer = name[len(layer_prefix):].split(".", 1)[0]
            if not layer.isascii() or not layer.isdecimal() or not 0 <= int(layer) < LAYERS:
                raise ValueError(f"{name}: invalid trunk layer")
            i = int(layer)
            layer_sizes[i] += size
            layer_names[i].append(name)
        else:
            unknown.append(name)
    if total != inventory.get("total_bytes"):
        raise ValueError("inventory total byte count mismatch")
    if unknown:
        raise ValueError("unassigned tensors: " + ", ".join(unknown[:12]) +
                         f" ({len(unknown)} total); add explicit rules")
    if seen != matched_rules:
        raise ValueError("unused placement rules: " + ", ".join(sorted(seen - matched_rules)))
    if not all(layer_sizes):
        raise ValueError("all 40 trunk layers must have assigned weights")
    host_bytes = sum(host.values())
    if host_bytes > host_budget:
        raise ValueError("host weight budget exceeded")
    # Three recurrent layers then one sparse layer. K and V, two heads,
    # width 256. Raw payload only; reserves must cover all additional costs.
    layer_kv = [context * 2 * 2 * 256 * kv_bytes if i % 4 == 3 else 0
                for i in range(LAYERS)]
    prefix_w, prefix_k = [0], [0]
    for w, k in zip(layer_sizes, layer_kv):
        prefix_w.append(prefix_w[-1] + w)
        prefix_k.append(prefix_k[-1] + k)
    best = None
    for cuts in combinations(range(1, LAYERS), n - 1):
        boundaries = (0, *cuts, LAYERS)
        weights, caches, used = [], [], []
        for i, (lo, hi) in enumerate(zip(boundaries, boundaries[1:])):
            weights.append(fixed[i] + prefix_w[hi] - prefix_w[lo])
            caches.append(prefix_k[hi] - prefix_k[lo])
            used.append(weights[-1] + caches[-1] + reserves[i])
        ratios = [Fraction(u, c) for u, c in zip(used, capacities)]
        score = (max(ratios), max(ratios) - min(ratios), cuts)
        if best is None or score < best[0]:
            best = (score, boundaries, weights, caches, used)
    _, boundaries, weights, caches, used = best
    devices = []
    for i, (lo, hi) in enumerate(zip(boundaries, boundaries[1:])):
        devices.append({
            "gpu": i, "layer_start": lo, "layer_end_exclusive": hi,
            "capacity_bytes": capacities[i], "reserve_bytes": reserves[i],
            "weight_bytes": weights[i], "raw_trunk_kv_bytes": caches[i],
            "total_planned_bytes": used[i], "remaining_bytes": capacities[i] - used[i],
            "tensor_names": fixed_names[i] + [name for j in range(lo, hi) for name in layer_names[j]],
        })
    return {
        "fits_estimate": all(u <= c for u, c in zip(used, capacities)),
        "context": context, "raw_kv_element_bytes": kv_bytes,
        "host_weight_bytes": host_bytes, "host_weight_budget_bytes": host_budget,
        "host_tensors": host, "deferred_tensors": deferred,
        "deferred_bytes": sum(deferred.values()), "devices": devices,
        "total_checkpoint_tensor_bytes": total,
        "limitations": ["No device allocation or throughput validation",
                        "Raw trunk KV excludes MTP, scales, indexer, recurrent state and padding",
                        "GPU reserves must cover all other runtime and allocator costs",
                        "Host weight budget excludes OS, pinned buffers and runtime",
                        "Host and deferred tensor rules require model-specific validation"],
    }


def gib_list(value):
    return [int(Fraction(x) * GIB) for x in value.split(",")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-gib", default="24,24,24,24")
    parser.add_argument("--reserve-gib", default="2,2,2,2")
    parser.add_argument("--host-weight-gib", type=int, default=200)
    parser.add_argument("--context", type=int, default=MAX_CONTEXT)
    parser.add_argument("--kv-bytes", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    try:
        with args.inventory.open(encoding="utf-8") as f:
            inventory = json.load(f)
        with args.rules.open(encoding="utf-8") as f:
            rules = json.load(f)
        report = plan(inventory, rules, gib_list(args.gpu_gib),
                      gib_list(args.reserve_gib), args.host_weight_gib * GIB,
                      args.context, args.kv_bytes)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True)
            f.write("\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"placement error: {exc}\n")
    for device in report["devices"]:
        print(f"GPU {device['gpu']}: layers {device['layer_start']}.."
              f"{device['layer_end_exclusive'] - 1}, "
              f"planned {device['total_planned_bytes']/GIB:.2f} GiB, "
              f"remaining {device['remaining_bytes']/GIB:.2f} GiB")
    print(f"Host weights: {report['host_weight_bytes']/GIB:.2f} GiB")
    print(f"Deferred weights: {report['deferred_bytes']/GIB:.2f} GiB")
    print("Estimated fit only" if report["fits_estimate"] else "Does not fit the given budgets")
    return 0 if report["fits_estimate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
