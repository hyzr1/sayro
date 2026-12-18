"""Build an ONNX language model for Sayro from a T3 checkpoint, such as a merged LoRA.

    python export_lm.py runs/lora1/merged/t3_cfg.safetensors --out models/language_model_lora_q4.onnx
    python export_lm.py CKPT/t3_cfg.safetensors --verify   # reproduce the pinned file from the original weights

The pinned models/language_model_q4.onnx came from ONNX Runtime GenAI's model
builder. A LoRA merged into T3 changes only the weights of its attention and MLP
projections, so this script keeps that graph unchanged and rewrites the 151
4-bit matrices (per layer: fused q/k/v, o, gate, up, down; plus the output head)
from the checkpoint. It uses the same symmetric blockwise quantization, so
the input names, cache layout and every other weight stay identical and Sayro's
engine runs it unchanged. Norm weights are copied in too, so a full fine-tune
that changed them would also be exported.

--verify quantizes the original checkpoint and requires the result to match the
pinned file byte for byte, which proves the packing before you trust an export.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper as nh
from safetensors.numpy import load_file

BLOCK = 32
PINNED = Path("models/language_model_q4.onnx")


def quantize_q4(weight):
    """ONNX Runtime symmetric 4-bit blockwise quantization of a (N, K) weight.

    Returns packed uint8 (N, K/32, 16) and float32 scales (N * K/32,), as MatMulNBits wants.
    """
    w = np.asarray(weight, np.float32)
    n, k = w.shape
    blocks = w.reshape(n, k // BLOCK, BLOCK)
    # Signed peak; on a tie between +a and -a ONNX Runtime keeps the negative one.
    low, high = blocks.min(-1), blocks.max(-1)
    peak = np.where(-low >= high, low, high)
    scale = (peak / np.float32(-8)).astype(np.float32)
    safe = np.where(scale != 0, scale, np.float32(1))[..., None]
    ratio = np.where(scale[..., None] != 0, blocks / safe, 0).astype(np.float32)
    rounded = np.floor(ratio + np.float32(0.5))  # halves round up, as in ONNX Runtime's quantizer
    q = np.clip(rounded + 8, 0, 15).astype(np.uint8)
    packed = (q[..., 0::2] | (q[..., 1::2] << 4)).astype(np.uint8)
    return packed, scale.reshape(-1)


def source_weights(state, onnx_name):
    """The (N, K) torch weight that an ONNX MatMulNBits initializer name stands for."""
    if onnx_name == "lm_head.MatMul.weight_Q4":
        return state["speech_head.weight"]
    m = re.fullmatch(r"model\.layers\.(\d+)\.(attn|mlp)\.(\w+)\.MatMul\.weight_Q4", onnx_name)
    if not m:
        raise KeyError(onnx_name)
    layer, block, proj = m.groups()
    prefix = f"tfmr.layers.{layer}"
    if proj == "qkv_proj":
        return np.concatenate([state[f"{prefix}.self_attn.{p}.weight"] for p in ("q_proj", "k_proj", "v_proj")])
    if block == "attn":
        return state[f"{prefix}.self_attn.{proj}.weight"]
    return state[f"{prefix}.mlp.{proj}.weight"]


def norm_source(onnx_name):
    """Torch name for a norm weight initializer, or None if the name is not a norm."""
    m = re.fullmatch(r"model\.layers\.(\d+)\.(input_layernorm|post_attention_layernorm)\.weight", onnx_name)
    if m:
        return f"tfmr.layers.{m.group(1)}.{m.group(2)}.weight"
    if onnx_name in ("model.layers.30.final_norm_layernorm.weight", "model.norm.weight"):
        return "tfmr.norm.weight"
    return None


def export(checkpoint, pinned=PINNED):
    state = load_file(str(checkpoint))
    model = onnx.load(str(pinned))
    inits = {i.name: i for i in model.graph.initializer}
    rewritten, norms, mismatched = 0, 0, []
    for node in model.graph.node:
        if node.op_type != "MatMulNBits":
            continue
        q_name, s_name = node.input[1], node.input[2]
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if attrs.get("bits") != 4 or attrs.get("block_size") != BLOCK or len(node.input) > 3:
            raise RuntimeError(f"{node.name}: unexpected quantization {attrs}")
        weight = source_weights(state, q_name)
        if weight.shape != (attrs["N"], attrs["K"]):
            raise RuntimeError(f"{q_name}: checkpoint shape {weight.shape} vs graph N={attrs['N']} K={attrs['K']}")
        packed, scales = quantize_q4(weight)
        old_q, old_s = nh.to_array(inits[q_name]), nh.to_array(inits[s_name])
        if packed.shape != old_q.shape or scales.shape != old_s.shape:
            raise RuntimeError(f"{q_name}: packed shape mismatch")
        if not (np.array_equal(packed, old_q) and np.array_equal(scales, old_s)):
            mismatched.append(q_name)
        inits[q_name].CopyFrom(nh.from_array(packed, q_name))
        inits[s_name].CopyFrom(nh.from_array(scales, s_name))
        rewritten += 1
    for name, init in inits.items():
        source = norm_source(name)
        if source is not None and source in state:
            old = nh.to_array(init)
            new = state[source].astype(old.dtype)
            if new.shape != old.shape:
                raise RuntimeError(f"{name}: norm shape mismatch")
            if not np.array_equal(new, old):
                mismatched.append(name)
            init.CopyFrom(nh.from_array(new, name))
            norms += 1
    return model, rewritten, norms, mismatched


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="t3_cfg.safetensors, original or merged")
    parser.add_argument("--out", help="Where to write the new ONNX model (weights go beside it as .onnx_data)")
    parser.add_argument("--pinned", default=str(PINNED))
    parser.add_argument("--verify", action="store_true", help="Require a byte-exact match with the pinned file")
    args = parser.parse_args()
    if not args.out and not args.verify:
        parser.error("Give --out, --verify or both")

    model, rewritten, norms, mismatched = export(args.checkpoint, args.pinned)
    print(f"rewrote {rewritten} quantized matrices and {norms} norm weights; {len(mismatched)} differ from the pinned file")
    if args.verify:
        if mismatched:
            print("VERIFY FAILED: " + ", ".join(mismatched[:5]) + (" ..." if len(mismatched) > 5 else ""))
            sys.exit(1)
        print("VERIFY OK: byte-identical to the pinned model")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(model, str(out), save_as_external_data=True, all_tensors_to_one_file=True,
                  location=out.name + "_data", size_threshold=1024)
        onnx.checker.check_model(str(out))
        print(f"wrote {out} and {out.name}_data")


if __name__ == "__main__":
    main()
