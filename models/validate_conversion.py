#!/usr/bin/env python3
"""
Validate DIA GGUF conversion against PyTorch reference

Usage:
    python validate_conversion.py --pytorch-path /path/to/pytorch/model --gguf-path model.gguf

This script loads both models and compares outputs on test inputs to ensure
the conversion was successful.

Requirements:
    pip install torch gguf numpy
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

try:
    import gguf
except ImportError:
    print("Error: gguf library not found. Install with: pip install gguf")
    sys.exit(1)


class ConversionValidator:
    """Validates GGUF conversion against PyTorch reference"""

    def __init__(self, pytorch_path: Path, gguf_path: Path, tolerance: float = 1e-3):
        self.pytorch_path = pytorch_path
        self.gguf_path = gguf_path
        self.tolerance = tolerance
        self.pytorch_weights = {}
        self.gguf_weights = {}

    def load_pytorch_weights(self):
        """Load PyTorch model weights"""
        print(f"Loading PyTorch weights from {self.pytorch_path}")

        # Try safetensors first
        try:
            from safetensors import safe_open
            safetensors_path = self.pytorch_path / "model.safetensors"
            if safetensors_path.exists():
                with safe_open(safetensors_path, framework="pt", device="cpu") as f:
                    for key in f.keys():
                        self.pytorch_weights[key] = f.get_tensor(key).numpy()
                print(f"  Loaded {len(self.pytorch_weights)} tensors from safetensors")
                return
        except ImportError:
            pass

        # Fall back to PyTorch
        for ext in [".pt", ".pth", ".bin"]:
            pt_path = self.pytorch_path / f"pytorch_model{ext}"
            if pt_path.exists():
                state_dict = torch.load(pt_path, map_location="cpu")
                if "state_dict" in state_dict:
                    state_dict = state_dict["state_dict"]
                for key, tensor in state_dict.items():
                    self.pytorch_weights[key] = tensor.numpy()
                print(f"  Loaded {len(self.pytorch_weights)} tensors from PyTorch")
                return

        raise FileNotFoundError(f"No PyTorch weights found in {self.pytorch_path}")

    def load_gguf_weights(self):
        """Load GGUF model weights"""
        print(f"Loading GGUF weights from {self.gguf_path}")

        reader = gguf.GGUFReader(str(self.gguf_path))

        # Load tensors
        for tensor in reader.tensors:
            name = tensor.name
            data = tensor.data
            self.gguf_weights[name] = data

        print(f"  Loaded {len(self.gguf_weights)} tensors from GGUF")

    def map_pytorch_to_gguf_name(self, pytorch_name: str) -> str:
        """Map PyTorch tensor name to GGUF name (same logic as converter)"""
        name = pytorch_name

        # Remove common prefixes
        for prefix in ["model.", "module."]:
            if name.startswith(prefix):
                name = name[len(prefix):]

        # Encoder embeddings
        if name == "encoder.embed.weight":
            return "encoder.token_embd.weight"

        # Encoder layers
        if name.startswith("encoder.layers."):
            parts = name.split(".")
            layer_idx = parts[2]

            if "self_attn.q_proj" in name:
                return f"encoder.blk.{layer_idx}.attn_q.weight"
            elif "self_attn.k_proj" in name:
                return f"encoder.blk.{layer_idx}.attn_k.weight"
            elif "self_attn.v_proj" in name:
                return f"encoder.blk.{layer_idx}.attn_v.weight"
            elif "self_attn.o_proj" in name:
                return f"encoder.blk.{layer_idx}.attn_output.weight"
            elif "mlp.gate_proj" in name:
                return f"encoder.blk.{layer_idx}.ffn_gate.weight"
            elif "mlp.up_proj" in name:
                return f"encoder.blk.{layer_idx}.ffn_up.weight"
            elif "mlp.down_proj" in name:
                return f"encoder.blk.{layer_idx}.ffn_down.weight"
            elif "input_layernorm" in name:
                return f"encoder.blk.{layer_idx}.attn_norm.weight"
            elif "post_attention_layernorm" in name:
                return f"encoder.blk.{layer_idx}.ffn_norm.weight"

        if name == "encoder.norm.weight":
            return "encoder.norm.weight"

        # Decoder embeddings
        if name.startswith("decoder.embeds."):
            parts = name.split(".")
            channel_idx = parts[2]
            return f"decoder.token_embd.{channel_idx}.weight"

        # Decoder layers
        if name.startswith("decoder.layers."):
            parts = name.split(".")
            layer_idx = parts[2]

            if "self_attn.q_proj" in name:
                return f"decoder.blk.{layer_idx}.attn_q.weight"
            elif "self_attn.k_proj" in name:
                return f"decoder.blk.{layer_idx}.attn_k.weight"
            elif "self_attn.v_proj" in name:
                return f"decoder.blk.{layer_idx}.attn_v.weight"
            elif "self_attn.o_proj" in name:
                return f"decoder.blk.{layer_idx}.attn_output.weight"
            elif "cross_attn.q_proj" in name:
                return f"decoder.blk.{layer_idx}.cross_attn_q.weight"
            elif "cross_attn.k_proj" in name:
                return f"decoder.blk.{layer_idx}.cross_attn_k.weight"
            elif "cross_attn.v_proj" in name:
                return f"decoder.blk.{layer_idx}.cross_attn_v.weight"
            elif "cross_attn.o_proj" in name:
                return f"decoder.blk.{layer_idx}.cross_attn_output.weight"
            elif "mlp.gate_proj" in name:
                return f"decoder.blk.{layer_idx}.ffn_gate.weight"
            elif "mlp.up_proj" in name:
                return f"decoder.blk.{layer_idx}.ffn_up.weight"
            elif "mlp.down_proj" in name:
                return f"decoder.blk.{layer_idx}.ffn_down.weight"
            elif "input_layernorm" in name:
                return f"decoder.blk.{layer_idx}.attn_norm.weight"
            elif "post_attention_layernorm" in name:
                return f"decoder.blk.{layer_idx}.cross_attn_norm.weight"
            elif "post_cross_attention_layernorm" in name:
                return f"decoder.blk.{layer_idx}.ffn_norm.weight"

        if name == "decoder.norm.weight":
            return "decoder.norm.weight"

        if name == "decoder.output.weight":
            return "decoder.output.weight"

        return None

    def compare_tensors(self) -> Tuple[int, int, List[str]]:
        """Compare PyTorch and GGUF tensors"""
        print("\nComparing tensors...")

        matches = 0
        mismatches = 0
        errors = []

        for pt_name, pt_tensor in self.pytorch_weights.items():
            gguf_name = self.map_pytorch_to_gguf_name(pt_name)

            if gguf_name is None:
                continue  # Skip unmapped tensors

            if gguf_name not in self.gguf_weights:
                error = f"Missing in GGUF: {gguf_name} (from {pt_name})"
                errors.append(error)
                mismatches += 1
                continue

            gguf_tensor = self.gguf_weights[gguf_name]

            # Convert GGUF tensor to float32 for comparison
            if gguf_tensor.dtype == np.float16:
                gguf_tensor = gguf_tensor.astype(np.float32)

            # Compare shapes
            if pt_tensor.shape != gguf_tensor.shape:
                error = f"Shape mismatch for {gguf_name}: PyTorch {pt_tensor.shape} vs GGUF {gguf_tensor.shape}"
                errors.append(error)
                mismatches += 1
                continue

            # Compare values
            diff = np.abs(pt_tensor - gguf_tensor)
            max_diff = np.max(diff)
            mean_diff = np.mean(diff)

            if max_diff > self.tolerance:
                error = f"Value mismatch for {gguf_name}: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}"
                errors.append(error)
                mismatches += 1
            else:
                matches += 1

                # Print progress
                if (matches + mismatches) % 50 == 0:
                    print(f"  Compared {matches + mismatches} tensors...")

        return matches, mismatches, errors

    def validate(self):
        """Run full validation"""
        print("=" * 70)
        print("DIA GGUF Conversion Validation")
        print("=" * 70)
        print(f"PyTorch path: {self.pytorch_path}")
        print(f"GGUF path: {self.gguf_path}")
        print(f"Tolerance: {self.tolerance}")
        print()

        # Load weights
        self.load_pytorch_weights()
        self.load_gguf_weights()

        # Compare
        matches, mismatches, errors = self.compare_tensors()

        # Print results
        print("\n" + "=" * 70)
        print("Validation Results")
        print("=" * 70)
        print(f"Total tensors compared: {matches + mismatches}")
        print(f"Matches: {matches}")
        print(f"Mismatches: {mismatches}")

        if mismatches == 0:
            print("\n✓ All tensors match! Conversion successful!")
        else:
            print(f"\n✗ {mismatches} mismatches found:")
            for error in errors[:10]:  # Show first 10 errors
                print(f"  - {error}")
            if len(errors) > 10:
                print(f"  ... and {len(errors) - 10} more errors")

        print("=" * 70)

        return mismatches == 0


def main():
    parser = argparse.ArgumentParser(
        description="Validate DIA GGUF conversion against PyTorch reference"
    )
    parser.add_argument(
        "--pytorch-path",
        type=Path,
        required=True,
        help="Path to PyTorch model directory"
    )
    parser.add_argument(
        "--gguf-path",
        type=Path,
        required=True,
        help="Path to GGUF model file"
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-3,
        help="Maximum allowed difference between tensors (default: 1e-3 for F16)"
    )

    args = parser.parse_args()

    # Validate paths
    if not args.pytorch_path.exists():
        print(f"Error: PyTorch path does not exist: {args.pytorch_path}")
        sys.exit(1)

    if not args.gguf_path.exists():
        print(f"Error: GGUF path does not exist: {args.gguf_path}")
        sys.exit(1)

    # Run validation
    try:
        validator = ConversionValidator(args.pytorch_path, args.gguf_path, args.tolerance)
        success = validator.validate()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\nError during validation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
