"""Read-only Qwen4 checkpoint audit. Standard library only; never reads tensor payloads."""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct

# Published text-model architecture; checkpoint keys are checked when present.
EXPECTED = {
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "vocab_size": 248320,
    "max_position_embeddings": 1048576,
}
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8,
               "I32": 4, "U32": 4, "I16": 2, "U16": 2, "I8": 1,
               "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1,
               "U64": 8}


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def read_header(path):
    """Validate the header and tensor spans without reading payload bytes."""
    size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path.name}: missing header length")
        length, = struct.unpack("<Q", prefix)
        if not 0 < length <= min(100_000_000, size - 8):
            raise ValueError(f"{path.name}: invalid header length")
        header = json.loads(stream.read(length))
    if not isinstance(header, dict):
        raise ValueError(f"{path.name}: expected header object")
    spans = []
    tensors = {}
    payload = size - 8 - length
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
        if not isinstance(shape, list) or any(type(x) is not int or x < 0 for x in shape):
            raise ValueError(f"{name}: invalid shape")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(x) is not int for x in offsets)):
            raise ValueError(f"{name}: invalid offsets")
        start, end = offsets
        if not 0 <= start <= end <= payload:
            raise ValueError(f"{name}: invalid tensor span")
        elements = 1
        for dim in shape:
            elements *= dim
        if dtype in DTYPE_BYTES and elements * DTYPE_BYTES[dtype] != end - start:
            raise ValueError(f"{name}: tensor byte count mismatch")
        spans.append((start, end))
        tensors[name] = {"dtype": dtype, "shape": shape, "bytes": end - start}
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError(f"{path.name}: overlapping or noncontiguous tensor spans")
        cursor = end
    if cursor != payload:
        raise ValueError(f"{path.name}: unindexed payload bytes")
    return tensors


def component(name):
    """Provisional classification; retain all tensor names for manual review."""
    name = name.lower()
    if "ngram" in name or "n_gram" in name:
        return "ngram"
    if name.startswith("mtp.") or ".mtp." in name:
        return "mtp"
    if "visual." in name or "vision" in name:
        return "vision"
    return "other"


def checkpoint_shards(root):
    index = root / "model.safetensors.index.json"
    if index.is_file():
        mapping = read_json(index)["weight_map"]
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("empty or invalid weight_map")
        names = sorted(set(mapping.values()))
    else:
        mapping = None
        names = ["model.safetensors"]
    for name in names:
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"invalid shard name: {name!r}")
    return names, mapping


def inspect(root):
    root = Path(root)
    config = read_json(root / "config.json")
    text = config.get("text_config") or config
    model_type = config.get("model_type") or text.get("model_type")
    if model_type != "qwen4_moe" and text.get("model_type") != "qwen4_moe":
        raise ValueError(f"expected qwen4_moe checkpoint, got {model_type!r}")
    mismatches = {key: {"expected": value, "actual": text[key]}
                  for key, value in EXPECTED.items() if key in text and text[key] != value}
    missing = [key for key in EXPECTED if key not in text]
    names, mapping = checkpoint_shards(root)
    tensors = {}
    dtype_bytes, component_bytes = Counter(), Counter()
    for shard in names:
        for name, entry in read_header(root / shard).items():
            if name in tensors:
                raise ValueError(f"duplicate tensor {name}")
            if mapping is not None and mapping.get(name) != shard:
                raise ValueError(f"{name}: shard does not match index")
            group = component(name)
            dtype_bytes[entry["dtype"]] += entry["bytes"]
            component_bytes[group] += entry["bytes"]
            tensors[name] = dict(entry, shard=shard, component=group)
    if mapping is not None and set(mapping) != set(tensors):
        raise ValueError("index contains missing tensors")
    quantization = config.get("quantization_config") or text.get("quantization_config")
    return {"model_type": model_type, "config": config, "expected": EXPECTED,
            "mismatches": mismatches, "missing_config_keys": missing,
            "quantization_config": quantization, "shards": names,
            "tensor_count": len(tensors), "total_bytes": sum(dtype_bytes.values()),
            "bytes_by_dtype": dict(dtype_bytes), "bytes_by_component": dict(component_bytes),
            "tensors": tensors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = inspect(args.model_dir)
    # Exclusive creation prevents accidental replacement of checkpoint files.
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(f"{report['tensor_count']} tensors, {report['total_bytes'] / 2**30:.2f} GiB")
    print("Dtype bytes:", report["bytes_by_dtype"])
    print("Component bytes (provisional):", report["bytes_by_component"])
    print("Missing config keys:", report["missing_config_keys"])
    if report["mismatches"] or report["quantization_config"]:
        print("Architecture mismatch or quantization metadata; review the report")
        return 1
    print("Audit written; not a certification of inference compatibility")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
