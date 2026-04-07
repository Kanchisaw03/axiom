#!/usr/bin/env python3
"""
AXIOM Weight Packer — Convert HuggingFace models to axiom_weights.img

Converts any HuggingFace CausalLM model into AXIOM's flat binary format.
The output file is used as the virtio-blk disk image for QEMU.

Usage:
    python tools/pack_weights.py --model MODEL --output axiom_weights.img --quant f32|f16|q4

Example:
    python tools/pack_weights.py \
        --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
        --output axiom_weights.img \
        --quant f32
"""

import argparse
import struct
import sys
import os

import torch
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer


# Architecture IDs matching AxiomManifest in Rust
ARCH_MAP = {
    "LlamaForCausalLM": 0,      # LLaMA 2
    "LlamaForCausalLM3": 1,     # LLaMA 3
    "Phi3ForCausalLM": 2,       # Phi-3 Mini
}

# Quantization IDs
QUANT_MAP = {
    "f32": 0,
    "f16": 1,
    "q4": 2,
}

# Manifest struct format (must match AxiomManifest in Rust, 512 bytes)
MANIFEST_FMT = "<8s I I I I I I I I I f f I Q Q Q Q Q Q 408s"
MANIFEST_SIZE = 512


def detect_arch(config):
    """Detect the model architecture from the HuggingFace config."""
    arch_name = config.architectures[0] if config.architectures else ""

    if "Llama" in arch_name or "llama" in arch_name.lower():
        # Distinguish LLaMA 2 vs 3 by vocab size or config keys
        if hasattr(config, 'rope_scaling') and config.rope_scaling:
            return 1  # LLaMA 3
        return 0  # LLaMA 2
    elif "Phi3" in arch_name or "phi3" in arch_name.lower():
        return 2
    else:
        print(f"WARNING: Unknown architecture '{arch_name}', defaulting to LLaMA2")
        return 0


def get_model_params(config):
    """Extract model parameters from HuggingFace config."""
    hidden_dim = config.hidden_size
    num_layers = config.num_hidden_layers
    num_heads = config.num_attention_heads
    num_kv_heads = getattr(config, 'num_key_value_heads', num_heads)
    head_dim = hidden_dim // num_heads
    ffn_dim = config.intermediate_size
    vocab_size = config.vocab_size
    max_seq_len = getattr(config, 'max_position_embeddings', 2048)
    rope_base = getattr(config, 'rope_theta', 10000.0)
    rms_eps = getattr(config, 'rms_norm_eps', 1e-5)

    return {
        'hidden_dim': hidden_dim,
        'num_layers': num_layers,
        'num_heads': num_heads,
        'num_kv_heads': num_kv_heads,
        'head_dim': head_dim,
        'ffn_dim': ffn_dim,
        'vocab_size': vocab_size,
        'max_seq_len': max_seq_len,
        'rope_base': rope_base,
        'rms_eps': rms_eps,
    }


def quantize_q4(tensor):
    """Quantize a tensor to Q4_0 format.

    Q4_0: groups of 32 elements, each stored as:
    - 1 x f32 scale factor
    - 16 x u8 (32 nibbles packed into 16 bytes)
    """
    flat = tensor.float().flatten()
    num_groups = (flat.numel() + 31) // 32
    padded = torch.zeros(num_groups * 32)
    padded[:flat.numel()] = flat

    result = bytearray()

    for g in range(num_groups):
        group = padded[g * 32:(g + 1) * 32]
        max_abs = group.abs().max().item()
        scale = max_abs / 7.0 if max_abs > 0 else 1.0

        # Quantize to [-8, 7] range
        quantized = torch.clamp(torch.round(group / scale), -8, 7).to(torch.int8)

        # Pack scale
        result.extend(struct.pack('<f', scale))

        # Pack nibbles (two per byte)
        for i in range(0, 32, 2):
            low = (quantized[i].item() + 8) & 0x0F
            high = (quantized[i + 1].item() + 8) & 0x0F
            result.append(low | (high << 4))

    return bytes(result)


def tensor_to_bytes(tensor, quant):
    """Convert a tensor to bytes in the specified quantization."""
    if quant == 'f32':
        return tensor.float().contiguous().numpy().tobytes()
    elif quant == 'f16':
        return tensor.half().contiguous().numpy().tobytes()
    elif quant == 'q4':
        return quantize_q4(tensor)
    else:
        raise ValueError(f"Unknown quantization: {quant}")


def compute_layer_size(params, quant):
    """Compute the size of one layer block in bytes."""
    h = params['hidden_dim']
    nh = params['num_heads']
    nkv = params['num_kv_heads']
    hd = params['head_dim']
    ffn = params['ffn_dim']

    if quant == 'f32':
        elem = 4
    elif quant == 'f16':
        elem = 2
    elif quant == 'q4':
        # Q4_0: 32 elements -> 4 (scale) + 16 (nibbles) = 20 bytes
        # So effective bytes per element ≈ 20/32 = 0.625
        elem = 1  # Will compute separately
    else:
        elem = 4

    if quant == 'q4':
        def q4_size(numel):
            groups = (numel + 31) // 32
            return groups * 20  # 4 bytes scale + 16 bytes data per group

        size = h * 4  # attn_norm (always f32)
        size += q4_size(h * nh * hd)    # wq
        size += q4_size(h * nkv * hd)   # wk
        size += q4_size(h * nkv * hd)   # wv
        size += q4_size(nh * hd * h)    # wo
        size += h * 4  # ffn_norm (always f32)
        size += q4_size(h * ffn)        # w_gate
        size += q4_size(h * ffn)        # w_up
        size += q4_size(ffn * h)        # w_down
    else:
        size = h * 4  # attn_norm (always f32)
        size += h * nh * hd * elem      # wq
        size += h * nkv * hd * elem     # wk
        size += h * nkv * hd * elem     # wv
        size += nh * hd * h * elem      # wo
        size += h * 4  # ffn_norm (always f32)
        size += h * ffn * elem          # w_gate
        size += h * ffn * elem          # w_up
        size += ffn * h * elem          # w_down

    return size


def pack_tokenizer(model_name):
    """Pack the tokenizer into AXIOM format.

    Format: [u32 vocab_size][u32 bos][u32 eos][N x TokenEntry]
    TokenEntry: [f32 score][32B token][u8 len][3B pad] = 40 bytes
    """
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    except Exception as e:
        print(f"WARNING: Could not load tokenizer: {e}")
        # Return minimal tokenizer
        data = struct.pack('<III', 256, 1, 2)
        for b in range(256):
            entry = struct.pack('<f', float(b))  # score
            token_bytes = bytes([b]) + b'\x00' * 31
            entry += token_bytes
            entry += struct.pack('<B3s', 1, b'\x00' * 3)
            data += entry
        return data

    vocab = tokenizer.get_vocab()
    vocab_size = len(vocab)
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 1
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 2

    data = struct.pack('<III', vocab_size, bos_id, eos_id)

    # Sort by token ID
    id_to_token = {v: k for k, v in vocab.items()}

    for t_id in range(vocab_size):
        token_str = id_to_token.get(t_id, f"<unk_{t_id}>")
        token_bytes = token_str.encode('utf-8', errors='replace')[:32]
        score = float(t_id)  # Simple score based on ID

        entry = struct.pack('<f', score)
        padded_token = token_bytes + b'\x00' * (32 - len(token_bytes))
        entry += padded_token
        entry += struct.pack('<B3s', len(token_bytes), b'\x00' * 3)
        data += entry

    return data


def main():
    parser = argparse.ArgumentParser(
        description='Pack HuggingFace model weights to AXIOM format'
    )
    parser.add_argument('--model', required=True,
                        help='HuggingFace model name or path')
    parser.add_argument('--output', default='axiom_weights.img',
                        help='Output file path')
    parser.add_argument('--quant', choices=['f32', 'f16', 'q4'], default='f32',
                        help='Quantization format')
    args = parser.parse_args()

    print(f"AXIOM Weight Packer")
    print(f"Model:  {args.model}")
    print(f"Output: {args.output}")
    print(f"Quant:  {args.quant}")
    print()

    # Load config
    print("Loading model config...")
    config = AutoConfig.from_pretrained(args.model)
    arch = detect_arch(config)
    params = get_model_params(config)

    print(f"Architecture: {arch} ({config.architectures})")
    for k, v in params.items():
        print(f"  {k}: {v}")

    layer_size = compute_layer_size(params, args.quant)
    print(f"Layer size: {layer_size:,} bytes")

    # Load model
    print("\nLoading model weights...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        device_map='cpu',
    )
    state = model.state_dict()

    # Print model keys for debugging
    print(f"Model has {len(state)} weight tensors")

    # Pack tokenizer
    print("\nPacking tokenizer...")
    tok_data = pack_tokenizer(args.model)
    print(f"Tokenizer: {len(tok_data):,} bytes")

    # Compute offsets
    embedding_offset = MANIFEST_SIZE  # Right after manifest

    # Detect embedding key
    embed_key = None
    for key in ['model.embed_tokens.weight', 'transformer.embd.wte.weight',
                'model.embed_tokens.weight']:
        if key in state:
            embed_key = key
            break

    if embed_key is None:
        print("WARNING: Could not find embedding weights, using first tensor")
        embed_key = list(state.keys())[0]

    embed_tensor = state[embed_key]
    embed_bytes = tensor_to_bytes(embed_tensor, args.quant)
    print(f"Embedding: {embed_key} -> {len(embed_bytes):,} bytes")

    layer_0_offset = embedding_offset + len(embed_bytes)

    # Detect LM head
    lm_head_key = None
    for key in ['lm_head.weight', 'model.lm_head.weight']:
        if key in state:
            lm_head_key = key
            break

    lm_head_bytes = b''
    if lm_head_key:
        lm_head_bytes = tensor_to_bytes(state[lm_head_key], args.quant)
    lm_head_offset = layer_0_offset + params['num_layers'] * layer_size

    tokenizer_offset = lm_head_offset + len(lm_head_bytes)
    tokenizer_size = len(tok_data)

    # Write manifest
    print(f"\nWriting {args.output}...")
    with open(args.output, 'wb') as f:
        manifest = struct.pack(
            MANIFEST_FMT,
            b'AXIOM001',               # magic
            arch,                       # arch
            params['hidden_dim'],       # hidden_dim
            params['num_layers'],       # num_layers
            params['num_heads'],        # num_heads
            params['num_kv_heads'],     # num_kv_heads
            params['head_dim'],         # head_dim
            params['ffn_dim'],          # ffn_dim
            params['vocab_size'],       # vocab_size
            params['max_seq_len'],      # max_seq_len
            params['rope_base'],        # rope_base
            params['rms_eps'],          # rms_eps
            QUANT_MAP[args.quant],      # quantization
            layer_size,                 # layer_size_bytes
            embedding_offset,           # embedding_offset
            layer_0_offset,             # layer_0_offset
            lm_head_offset,             # lm_head_offset
            tokenizer_offset,           # tokenizer_offset
            tokenizer_size,             # tokenizer_size
            b'\x00' * 404,              # padding
        )
        assert len(manifest) == MANIFEST_SIZE, f"Manifest is {len(manifest)} bytes, expected {MANIFEST_SIZE}"
        f.write(manifest)

        # Write embedding
        print(f"  Embedding: offset={embedding_offset:#x} size={len(embed_bytes):,}")
        f.write(embed_bytes)

        # Write layers
        for layer_idx in range(params['num_layers']):
            layer_data = bytearray()
            prefix = f"model.layers.{layer_idx}"

            # Key mapping for different architectures
            weight_keys = [
                (f"{prefix}.input_layernorm.weight", 'f32'),  # Always f32
                (f"{prefix}.self_attn.q_proj.weight", args.quant),
                (f"{prefix}.self_attn.k_proj.weight", args.quant),
                (f"{prefix}.self_attn.v_proj.weight", args.quant),
                (f"{prefix}.self_attn.o_proj.weight", args.quant),
                (f"{prefix}.post_attention_layernorm.weight", 'f32'),  # Always f32
                (f"{prefix}.mlp.gate_proj.weight", args.quant),
                (f"{prefix}.mlp.up_proj.weight", args.quant),
                (f"{prefix}.mlp.down_proj.weight", args.quant),
            ]

            for key, q in weight_keys:
                if key in state:
                    t_bytes = tensor_to_bytes(state[key], q)
                    layer_data.extend(t_bytes)
                else:
                    print(f"  WARNING: Missing weight {key}")

            # Pad to exact layer size
            if len(layer_data) < layer_size:
                layer_data.extend(b'\x00' * (layer_size - len(layer_data)))
            elif len(layer_data) > layer_size:
                print(f"  WARNING: Layer {layer_idx} is {len(layer_data):,}B, expected {layer_size:,}B")
                layer_data = layer_data[:layer_size]

            f.write(bytes(layer_data))
            if (layer_idx + 1) % 4 == 0 or layer_idx == params['num_layers'] - 1:
                print(f"  Layers: {layer_idx + 1}/{params['num_layers']} written")

        # Write LM head
        print(f"  LM head: offset={lm_head_offset:#x} size={len(lm_head_bytes):,}")
        f.write(lm_head_bytes)

        # Write tokenizer
        print(f"  Tokenizer: offset={tokenizer_offset:#x} size={tokenizer_size:,}")
        f.write(tok_data)

    total_size = os.path.getsize(args.output)
    print(f"\nDone! Total size: {total_size:,} bytes ({total_size / (1024**3):.2f} GB)")

    # Verify by reading back manifest
    print("\nVerifying...")
    with open(args.output, 'rb') as f:
        verify_data = f.read(MANIFEST_SIZE)
        verify = struct.unpack(MANIFEST_FMT, verify_data)
        assert verify[0] == b'AXIOM001', f"Magic mismatch: {verify[0]}"
        print(f"  Magic: OK (AXIOM001)")
        print(f"  Arch: {verify[1]}")
        print(f"  Hidden: {verify[2]}")
        print(f"  Layers: {verify[3]}")
        print(f"  Heads: {verify[4]}/{verify[5]}")
        print(f"  Vocab: {verify[8]}")
        print(f"  Quant: {verify[12]}")
    print("Verification passed!")


if __name__ == '__main__':
    main()
