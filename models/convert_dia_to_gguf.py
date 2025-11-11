#!/usr/bin/env python3
"""
Convert DIA 1.6B TTS model from PyTorch to GGUF format

Usage:
    python convert_dia_to_gguf.py --model-path /path/to/dia/checkpoint --output-path model.gguf

Requirements:
    pip install torch safetensors gguf numpy huggingface-hub
"""

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from safetensors import safe_open

try:
    import gguf
except ImportError:
    print("Error: gguf library not found. Install with: pip install gguf")
    sys.exit(1)


class DiaConverter:
    """Converts DIA PyTorch model to GGUF format"""

    def __init__(self, model_path: Path, output_path: Path, dtype: str = "f16"):
        self.model_path = model_path
        self.output_path = output_path
        self.dtype = dtype
        self.config = None
        self.weights = {}

    def load_config(self):
        """Load model configuration"""
        config_path = self.model_path / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Config not found at {config_path}")

        with open(config_path, 'r') as f:
            self.config = json.load(f)

        print(f"Loaded config: {self.config.get('model_type', 'unknown')}")
        print(f"  Encoder layers: {self.config.get('encoder', {}).get('n_layers', 'unknown')}")
        print(f"  Decoder layers: {self.config.get('decoder', {}).get('n_layers', 'unknown')}")

    def load_weights(self):
        """Load model weights from safetensors or PyTorch format"""
        # Try safetensors first (preferred)
        safetensors_path = self.model_path / "model.safetensors"
        if safetensors_path.exists():
            print(f"Loading weights from {safetensors_path}")
            with safe_open(safetensors_path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    self.weights[key] = f.get_tensor(key)
            print(f"Loaded {len(self.weights)} tensors from safetensors")
            return

        # Fall back to PyTorch .pt/.pth files
        for ext in [".pt", ".pth", ".bin"]:
            pt_path = self.model_path / f"pytorch_model{ext}"
            if pt_path.exists():
                print(f"Loading weights from {pt_path}")
                state_dict = torch.load(pt_path, map_location="cpu")
                if "state_dict" in state_dict:
                    self.weights = state_dict["state_dict"]
                else:
                    self.weights = state_dict
                print(f"Loaded {len(self.weights)} tensors from PyTorch")
                return

        raise FileNotFoundError(f"No model weights found in {self.model_path}")

    def map_tensor_name(self, pytorch_name: str) -> Optional[str]:
        """Map PyTorch tensor name to GGUF tensor name"""

        # Remove common prefixes
        name = pytorch_name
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

            # Self-attention
            if "self_attn.q_proj" in name:
                return f"encoder.blk.{layer_idx}.attn_q.weight"
            elif "self_attn.k_proj" in name:
                return f"encoder.blk.{layer_idx}.attn_k.weight"
            elif "self_attn.v_proj" in name:
                return f"encoder.blk.{layer_idx}.attn_v.weight"
            elif "self_attn.o_proj" in name:
                return f"encoder.blk.{layer_idx}.attn_output.weight"

            # MLP
            elif "mlp.gate_proj" in name:
                return f"encoder.blk.{layer_idx}.ffn_gate.weight"
            elif "mlp.up_proj" in name:
                return f"encoder.blk.{layer_idx}.ffn_up.weight"
            elif "mlp.down_proj" in name:
                return f"encoder.blk.{layer_idx}.ffn_down.weight"

            # Layer norm
            elif "input_layernorm" in name:
                return f"encoder.blk.{layer_idx}.attn_norm.weight"
            elif "post_attention_layernorm" in name:
                return f"encoder.blk.{layer_idx}.ffn_norm.weight"

        # Encoder final norm
        if name == "encoder.norm.weight":
            return "encoder.norm.weight"

        # Decoder embeddings (9 channels)
        if name.startswith("decoder.embeds."):
            parts = name.split(".")
            channel_idx = parts[2]
            return f"decoder.token_embd.{channel_idx}.weight"

        # Decoder layers
        if name.startswith("decoder.layers."):
            parts = name.split(".")
            layer_idx = parts[2]

            # Self-attention
            if "self_attn.q_proj" in name:
                return f"decoder.blk.{layer_idx}.attn_q.weight"
            elif "self_attn.k_proj" in name:
                return f"decoder.blk.{layer_idx}.attn_k.weight"
            elif "self_attn.v_proj" in name:
                return f"decoder.blk.{layer_idx}.attn_v.weight"
            elif "self_attn.o_proj" in name:
                return f"decoder.blk.{layer_idx}.attn_output.weight"

            # Cross-attention
            elif "cross_attn.q_proj" in name:
                return f"decoder.blk.{layer_idx}.cross_attn_q.weight"
            elif "cross_attn.k_proj" in name:
                return f"decoder.blk.{layer_idx}.cross_attn_k.weight"
            elif "cross_attn.v_proj" in name:
                return f"decoder.blk.{layer_idx}.cross_attn_v.weight"
            elif "cross_attn.o_proj" in name:
                return f"decoder.blk.{layer_idx}.cross_attn_output.weight"

            # MLP
            elif "mlp.gate_proj" in name:
                return f"decoder.blk.{layer_idx}.ffn_gate.weight"
            elif "mlp.up_proj" in name:
                return f"decoder.blk.{layer_idx}.ffn_up.weight"
            elif "mlp.down_proj" in name:
                return f"decoder.blk.{layer_idx}.ffn_down.weight"

            # Layer norms
            elif "input_layernorm" in name:
                return f"decoder.blk.{layer_idx}.attn_norm.weight"
            elif "post_attention_layernorm" in name:
                return f"decoder.blk.{layer_idx}.cross_attn_norm.weight"
            elif "post_cross_attention_layernorm" in name:
                return f"decoder.blk.{layer_idx}.ffn_norm.weight"

        # Decoder final norm
        if name == "decoder.norm.weight":
            return "decoder.norm.weight"

        # Decoder output projection
        if name == "decoder.output.weight":
            return "decoder.output.weight"

        # Unknown tensor
        print(f"Warning: Unknown tensor {pytorch_name}, skipping")
        return None

    def convert_dtype(self, tensor: torch.Tensor) -> np.ndarray:
        """Convert tensor to target dtype"""
        if self.dtype == "f32":
            return tensor.float().numpy()
        elif self.dtype == "f16":
            return tensor.half().numpy()
        else:
            raise ValueError(f"Unsupported dtype: {self.dtype}")

    def write_gguf(self):
        """Write GGUF file"""
        print(f"\nWriting GGUF file to {self.output_path}")

        # Create GGUF writer
        gguf_writer = gguf.GGUFWriter(str(self.output_path), "dia")

        # Write metadata
        encoder_config = self.config.get("encoder", {})
        decoder_config = self.config.get("decoder", {})

        gguf_writer.add_string("general.architecture", "dia")
        gguf_writer.add_string("general.name", "Dia-1.6B")
        gguf_writer.add_uint32("general.file_type", 1 if self.dtype == "f16" else 0)

        # Encoder config
        gguf_writer.add_uint32("dia.encoder.hidden_size", encoder_config.get("hidden_size", 1024))
        gguf_writer.add_uint32("dia.encoder.layers", encoder_config.get("n_layers", 12))
        gguf_writer.add_uint32("dia.encoder.heads", encoder_config.get("n_heads", 16))
        gguf_writer.add_uint32("dia.encoder.kv_heads", encoder_config.get("n_kv_heads", 16))
        gguf_writer.add_uint32("dia.encoder.intermediate_size", encoder_config.get("intermediate_size", 4096))
        gguf_writer.add_uint32("dia.encoder.vocab_size", encoder_config.get("vocab_size", 256))
        gguf_writer.add_uint32("dia.encoder.max_seq_len", encoder_config.get("max_position_embeddings", 1024))

        # Decoder config
        gguf_writer.add_uint32("dia.decoder.hidden_size", decoder_config.get("hidden_size", 2048))
        gguf_writer.add_uint32("dia.decoder.layers", decoder_config.get("n_layers", 18))
        gguf_writer.add_uint32("dia.decoder.heads", decoder_config.get("n_heads", 16))
        gguf_writer.add_uint32("dia.decoder.kv_heads", decoder_config.get("n_kv_heads", 4))
        gguf_writer.add_uint32("dia.decoder.intermediate_size", decoder_config.get("intermediate_size", 8192))
        gguf_writer.add_uint32("dia.decoder.vocab_size", decoder_config.get("vocab_size", 1028))
        gguf_writer.add_uint32("dia.decoder.max_seq_len", decoder_config.get("max_position_embeddings", 3072))
        gguf_writer.add_uint32("dia.decoder.num_channels", decoder_config.get("num_channels", 9))

        # Audio config
        gguf_writer.add_uint32("dia.audio.sample_rate", 44100)
        gguf_writer.add_uint32("dia.audio.codebook_size", 1024)

        # RoPE config
        gguf_writer.add_float32("dia.rope.freq_base", self.config.get("rope_theta", 10000.0))

        # Normalization
        gguf_writer.add_float32("dia.rms_norm_eps", self.config.get("rms_norm_eps", 1e-6))

        # Convert and write tensors
        print("\nConverting tensors...")
        converted_count = 0
        skipped_count = 0

        for pytorch_name, tensor in self.weights.items():
            gguf_name = self.map_tensor_name(pytorch_name)
            if gguf_name is None:
                skipped_count += 1
                continue

            # Convert dtype
            converted_tensor = self.convert_dtype(tensor)

            # Add tensor to GGUF
            gguf_writer.add_tensor(gguf_name, converted_tensor)
            converted_count += 1

            if converted_count % 10 == 0:
                print(f"  Converted {converted_count} tensors...")

        print(f"\nConverted {converted_count} tensors ({skipped_count} skipped)")

        # Write file
        print("Writing GGUF file...")
        gguf_writer.write_header_to_file()
        gguf_writer.write_kv_data_to_file()
        gguf_writer.write_tensors_to_file()
        gguf_writer.close()

        # Print file size
        file_size = self.output_path.stat().st_size / (1024 ** 3)
        print(f"\nDone! Output file: {self.output_path}")
        print(f"File size: {file_size:.2f} GB")

    def convert(self):
        """Run the full conversion pipeline"""
        print("=" * 60)
        print("DIA PyTorch to GGUF Converter")
        print("=" * 60)
        print(f"Model path: {self.model_path}")
        print(f"Output path: {self.output_path}")
        print(f"Data type: {self.dtype}")
        print()

        # Load config and weights
        self.load_config()
        self.load_weights()

        # Write GGUF
        self.write_gguf()

        print("\n" + "=" * 60)
        print("Conversion complete!")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Convert DIA 1.6B TTS model from PyTorch to GGUF format"
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Path to DIA PyTorch model directory (containing config.json and weights)"
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        required=True,
        help="Output GGUF file path"
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["f32", "f16"],
        default="f16",
        help="Output data type (default: f16)"
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download model from Hugging Face if not found locally"
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default="nari-labs/Dia-1.6B-0626",
        help="Hugging Face repository ID (default: nari-labs/Dia-1.6B-0626)"
    )

    args = parser.parse_args()

    # Download model if requested
    if args.download and not args.model_path.exists():
        print(f"Downloading model from {args.hf_repo}...")
        try:
            from huggingface_hub import snapshot_download
            args.model_path = Path(snapshot_download(
                repo_id=args.hf_repo,
                local_dir=str(args.model_path)
            ))
            print(f"Downloaded to {args.model_path}")
        except ImportError:
            print("Error: huggingface_hub not installed. Install with: pip install huggingface-hub")
            sys.exit(1)
        except Exception as e:
            print(f"Error downloading model: {e}")
            sys.exit(1)

    # Validate paths
    if not args.model_path.exists():
        print(f"Error: Model path does not exist: {args.model_path}")
        print("Use --download to download from Hugging Face")
        sys.exit(1)

    # Create output directory if needed
    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    # Run conversion
    try:
        converter = DiaConverter(args.model_path, args.output_path, args.dtype)
        converter.convert()
    except Exception as e:
        print(f"\nError during conversion: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
