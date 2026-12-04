"""Validate a candidate native Qwen4 trunk binding against a checkpoint audit.

No payload reads, GPU allocation, inferred aliases, or weight conversion.
Names/layouts are candidate upstream conventions until a real audit passes.
"""
import argparse
import json
import math
from pathlib import Path

H, B, R, L, E, I = 2048, 4, 256, 40, 256, 512
V, Q, K, D = 248320, 16, 2, 256
LH, LV, LD, VD = 16, 32, 128, 128
IH, ID = 4, 128
RW = H * B


def requirements(prefix, expert_layout, engram_layer, embedding_width, tied_head):
    if not prefix or not prefix.endswith("."):
        raise ValueError("text prefix must end in a dot")
    if expert_layout not in ("fused", "separate"):
        raise ValueError("invalid expert layout")
    if not 0 <= engram_layer < L or not 1 <= embedding_width <= 65536:
        raise ValueError("explicit valid Engram layer and embedding width required")
    specs = {}

    def add(role, name, shape, dtype="BF16", layout="direct"):
        if role in specs:
            raise ValueError(f"duplicate role: {role}")
        specs[role] = {"tensor": name, "shape": list(shape), "dtype": dtype, "layout": layout}

    def hc(role, p, inject):
        add(role + ".norm", p + "hc_norm.weight", (B, H), layout="flatten_branches")
        add(role + ".down", p + "input_mix_weight_down.weight", (R, RW))
        add(role + ".up", p + "input_mix_weight_up.weight", (RW, R))
        if inject:
            add(role + ".inject", p + "block_inject_weight.weight", (B, RW),
                layout="append_rows_to_down")

    add("embedding", prefix + "embed_tokens.weight", (V, H))
    add("head", prefix + "embed_tokens.weight" if tied_head else "lm_head.weight", (V, H),
        layout="explicit_tied_embedding" if tied_head else "direct")
    hc("final_hc", prefix + "hyper_connection_mixer.", False)
    for l in range(L):
        role = f"layers.{l}"
        p = prefix + role + "."
        hc(role + ".mixer_hc", p + "attn_hyper_connection.", True)
        hc(role + ".moe_hc", p + "mlp_hyper_connection.", True)
        if l % 4 == 3:
            a = p + "self_attn."
            add(role + ".q_gate", a + "q_proj.weight", (2 * Q * D, H),
                layout="split_per_head_q_then_gate")
            for nm in ("k", "v"):
                add(role + "." + nm, a + nm + "_proj.weight", (K * D, H))
            add(role + ".out", a + "o_proj.weight", (H, Q * D))
            add(role + ".index_qk", a + "indexer.index_qk_proj.weight", ((IH + 1) * ID, H),
                layout="split_index_queries_then_key")
            for nm in ("q", "k"):
                add(role + "." + nm + "_norm", a + nm + "_norm.weight", (D,))
                add(role + ".index_" + nm + "_norm", a + "indexer." + nm + "_layernorm.weight", (ID,))
        else:
            a = p + "linear_attn."
            channels = 2 * LH * LD + LV * VD
            add(role + ".qkv", a + "in_proj_qkv.weight", (channels, H))
            add(role + ".z", a + "in_proj_z.weight", (LV * VD, H))
            for nm in ("a", "b"):
                add(role + "." + nm, a + "in_proj_" + nm + ".weight", (LV, H))
            add(role + ".out", a + "out_proj.weight", (H, LV * VD))
            add(role + ".conv", a + "conv1d.weight", (channels, 1, 4), layout="flatten_unit_axis")
            add(role + ".A_log", a + "A_log", (LV,), layout="widen_then_negative_exp")
            add(role + ".dt_bias", a + "dt_bias", (LV,), layout="widen_fp32")
            add(role + ".norm", a + "norm.weight", (VD,))
        a = p + "mlp."
        add(role + ".router", a + "gate.weight", (E, H))
        add(role + ".shared_gate", a + "shared_expert_gate.weight", (1, H))
        if expert_layout == "fused":
            add(role + ".experts.gate_up", a + "experts.gate_up_proj", (E, 2 * I, H),
                layout="expert_major_gate_then_up")
            add(role + ".experts.down", a + "experts.down_proj", (E, H, I),
                layout="expert_major")
        else:
            for e in range(E):
                for nm, shape in (("gate", (I, H)), ("up", (I, H)), ("down", (H, I))):
                    add(f"{role}.experts.{e}.{nm}", f"{a}experts.{e}.{nm}_proj.weight", shape)
        for nm, shape in (("gate", (I, H)), ("up", (I, H)), ("down", (H, I))):
            add(role + ".shared." + nm, a + "shared_expert." + nm + "_proj.weight", shape)
        if l == engram_layer:
            a = p + "ple."
            add(role + ".engram.key", a + "key_proj.weight", (RW, embedding_width))
            add(role + ".engram.value", a + "value_proj.weight", (H, embedding_width))
            for nm in ("key", "query", "conv"):
                add(role + ".engram." + nm + "_norm", a + "norm_" + nm + ".weight", (B, H),
                    layout="flatten_branches")
            add(role + ".engram.conv", a + "conv1d.weight", (RW, 1, 4), layout="flatten_unit_axis")
    return specs


def bind(inventory, specs, deferred_prefixes):
    if inventory.get("model_type") != "qwen4_moe" or inventory.get("mismatches") or inventory.get("quantization_config"):
        raise ValueError("audit is not an unquantized compatible Qwen4 checkpoint")
    tensors = inventory["tensors"]
    if inventory.get("tensor_count") != len(tensors):
        raise ValueError("audit tensor count mismatch")
    if len(set(deferred_prefixes)) != len(deferred_prefixes) or any(not x for x in deferred_prefixes):
        raise ValueError("empty or duplicate deferred prefix")
    used, bindings, errors = set(), {}, []
    total = 0
    for name, entry in tensors.items():
        nbytes = entry["bytes"]
        if type(nbytes) is not int or nbytes <= 0:
            raise ValueError(f"{name}: invalid audit bytes")
        total += nbytes
    if total != inventory.get("total_bytes"):
        raise ValueError("audit total byte mismatch")
    for role, spec in specs.items():
        name = spec["tensor"]
        entry = tensors.get(name)
        if entry is None:
            errors.append(f"{role}: missing {name}")
            continue
        used.add(name)
        if entry["dtype"] != spec["dtype"] or entry["shape"] != spec["shape"]:
            errors.append(f"{role}: {name} expected {spec['dtype']} {spec['shape']}, got {entry['dtype']} {entry['shape']}")
            continue
        if entry["bytes"] != math.prod(spec["shape"]) * 2:
            errors.append(f"{role}: {name} byte count mismatch")
            continue
        bindings[role] = dict(spec, bytes=entry["bytes"])
    deferred, unknown, matched = {}, [], set()
    for name, entry in tensors.items():
        matches = [p for p in deferred_prefixes if name.startswith(p)]
        if name in used:
            if matches:
                errors.append(f"{name}: required tensor also deferred")
            continue
        if len(matches) != 1:
            unknown.append(name)
            continue
        matched.add(matches[0])
        deferred[name] = entry
    for p in sorted(set(deferred_prefixes) - matched):
        errors.append(f"unused deferred prefix: {p}")
    if unknown:
        errors.extend(f"unclassified or ambiguous tensor: {name}" for name in sorted(unknown))
    # Count unique source tensors, not role references (explicit tied head).
    bound_sources = {entry["tensor"]: entry["bytes"] for entry in bindings.values()}
    return {"schema_version": 1, "candidate_layout": "upstream-flash-next",
            "validated_trunk_headers": not errors, "inference_verified": False,
            "missing_config_keys": inventory.get("missing_config_keys", []),
            "bindings": bindings, "required_roles": len(specs),
            "bound_source_bytes": sum(bound_sources.values()),
            "deferred": deferred, "deferred_bytes": sum(t["bytes"] for t in deferred.values()),
            "errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--text-prefix", default="model.language_model.")
    parser.add_argument("--expert-layout", choices=("fused", "separate"), required=True)
    parser.add_argument("--engram-layer", type=int, required=True)
    parser.add_argument("--engram-width", type=int, required=True)
    parser.add_argument("--tied-head", action="store_true")
    parser.add_argument("--defer-prefix", action="append", default=[])
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    specs = requirements(args.text_prefix, args.expert_layout, args.engram_layer,
                         args.engram_width, args.tied_head)
    report = bind(inventory, specs, args.defer_prefix)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(f"{len(report['bindings'])}/{report['required_roles']} roles validated")
    for error in report["errors"][:25]:
        print(error)
    print(f"{len(report['errors'])} binding errors; report: {args.output}")
    return 0 if report["validated_trunk_headers"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
