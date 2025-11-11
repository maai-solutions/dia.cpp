#!/usr/bin/env python3
"""
Convert Descript Audio Codec (DAC) to GGUF format

Usage:
    python convert_dac_to_gguf.py --output-path dac_44khz.gguf

Requirements:
    pip install descript-audio-codec torch gguf numpy
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

try:
    import gguf
except ImportError:
    print("Error: gguf library not found. Install with: pip install gguf")
    sys.exit(1)

try:
    import dac
    from dac.model import DAC
except ImportError:
    print("Error: descript-audio-codec not found. Install with: pip install descript-audio-codec")
    sys.exit(1)


class DACConverter:
    """Converts DAC model to GGUF format"""

    def __init__(self, output_path: Path, sample_rate: int = 44100, dtype: str = "f16"):
        self.output_path = output_path
        self.sample_rate = sample_rate
        self.dtype = dtype
        self.model = None
        self.config = None

    def load_dac_model(self):
        """Load DAC model from official source"""
        print(f"Loading DAC model (sample rate: {self.sample_rate} Hz)...")

        # Load pre-trained DAC model
        model_path = dac.utils.download(model_type="44khz")
        self.model = DAC.load(model_path)
        self.model.eval()

        print(f"DAC model loaded from {model_path}")

        # Extract config
        self.config = {
            "sample_rate": self.sample_rate,
            "encoder_dim": self.model.encoder_dim,
            "encoder_rates": self.model.encoder_rates,
            "latent_dim": self.model.latent_dim if hasattr(self.model, "latent_dim") else 512,
            "n_codebooks": self.model.n_codebooks,
            "codebook_size": self.model.codebook_size,
            "codebook_dim": self.model.codebook_dim,
            "decoder_dim": self.model.decoder_dim,
            "decoder_rates": self.model.decoder_rates,
        }

        print("\nDAC Configuration:")
        for key, value in self.config.items():
            print(f"  {key}: {value}")

    def map_tensor_name(self, pytorch_name: str) -> Optional[str]:
        """Map PyTorch DAC tensor name to GGUF name"""

        # Remove common prefixes
        name = pytorch_name
        for prefix in ["model.", "module."]:
            if name.startswith(prefix):
                name = name[len(prefix):]

        # Encoder
        if name.startswith("encoder."):
            # Block structure
            if ".block." in name:
                parts = name.split(".")
                block_idx = parts[2]
                rest = ".".join(parts[3:])
                return f"dac.encoder.block.{block_idx}.{rest}"
            else:
                return f"dac.{name}"

        # Quantizer
        if name.startswith("quantizer."):
            if "codebooks" in name:
                return f"dac.quantizer.codebooks"
            else:
                return f"dac.{name}"

        # Decoder
        if name.startswith("decoder."):
            # Block structure
            if ".block." in name:
                parts = name.split(".")
                block_idx = parts[2]
                rest = ".".join(parts[3:])
                return f"dac.decoder.block.{block_idx}.{rest}"
            else:
                return f"dac.{name}"

        # Unknown tensor - keep as is with dac prefix
        return f"dac.{name}"

    def convert_dtype(self, tensor: torch.Tensor) -> np.ndarray:
        """Convert tensor to target dtype"""
        if self.dtype == "f32":
            return tensor.float().cpu().numpy()
        elif self.dtype == "f16":
            return tensor.half().cpu().numpy()
        else:
            raise ValueError(f"Unsupported dtype: {self.dtype}")

    def write_gguf(self):
        """Write GGUF file"""
        print(f"\nWriting GGUF file to {self.output_path}")

        # Create GGUF writer
        gguf_writer = gguf.GGUFWriter(str(self.output_path), "dac")

        # Write metadata
        gguf_writer.add_string("general.architecture", "dac")
        gguf_writer.add_string("general.name", f"DAC-{self.sample_rate}Hz")
        gguf_writer.add_uint32("general.file_type", 1 if self.dtype == "f16" else 0)

        # DAC config
        gguf_writer.add_uint32("dac.sample_rate", self.config["sample_rate"])
        gguf_writer.add_uint32("dac.encoder_dim", self.config["encoder_dim"])
        gguf_writer.add_array("dac.encoder_rates", self.config["encoder_rates"])
        gguf_writer.add_uint32("dac.latent_dim", self.config["latent_dim"])
        gguf_writer.add_uint32("dac.n_codebooks", self.config["n_codebooks"])
        gguf_writer.add_uint32("dac.codebook_size", self.config["codebook_size"])
        gguf_writer.add_uint32("dac.codebook_dim", self.config["codebook_dim"])
        gguf_writer.add_uint32("dac.decoder_dim", self.config["decoder_dim"])
        gguf_writer.add_array("dac.decoder_rates", self.config["decoder_rates"])

        # Extract state dict
        state_dict = self.model.state_dict()

        # Convert and write tensors
        print("\nConverting tensors...")
        converted_count = 0

        for pytorch_name, tensor in state_dict.items():
            gguf_name = self.map_tensor_name(pytorch_name)

            # Convert dtype
            converted_tensor = self.convert_dtype(tensor)

            # Add tensor to GGUF
            gguf_writer.add_tensor(gguf_name, converted_tensor)
            converted_count += 1

            if converted_count % 10 == 0:
                print(f"  Converted {converted_count} tensors...")

        print(f"\nConverted {converted_count} tensors")

        # Write file
        print("Writing GGUF file...")
        gguf_writer.write_header_to_file()
        gguf_writer.write_kv_data_to_file()
        gguf_writer.write_tensors_to_file()
        gguf_writer.close()

        # Print file size
        file_size = self.output_path.stat().st_size / (1024 ** 2)
        print(f"\nDone! Output file: {self.output_path}")
        print(f"File size: {file_size:.2f} MB")

    def validate(self):
        """Validate DAC encoding/decoding"""
        print("\nValidating DAC model...")

        # Create a test signal
        duration = 1.0  # 1 second
        signal = torch.randn(1, 1, int(self.sample_rate * duration))

        print(f"Test signal shape: {signal.shape}")

        # Encode
        with torch.no_grad():
            codes = self.model.encode(signal)

        print(f"Encoded codes shape: {codes.shape}")
        print(f"Codes range: [{codes.min().item()}, {codes.max().item()}]")
        print(f"Expected range: [0, {self.config['codebook_size'] - 1}]")

        # Decode
        with torch.no_grad():
            reconstructed = self.model.decode(codes)

        print(f"Reconstructed audio shape: {reconstructed.shape}")

        # Check reconstruction
        if reconstructed.shape == signal.shape:
            print("✓ Shape validation passed")
        else:
            print(f"✗ Shape mismatch: {reconstructed.shape} != {signal.shape}")

        print("\nValidation complete!")

    def convert(self):
        """Run the full conversion pipeline"""
        print("=" * 60)
        print("DAC to GGUF Converter")
        print("=" * 60)
        print(f"Sample rate: {self.sample_rate} Hz")
        print(f"Output path: {self.output_path}")
        print(f"Data type: {self.dtype}")
        print()

        # Load DAC model
        self.load_dac_model()

        # Validate
        self.validate()

        # Write GGUF
        self.write_gguf()

        print("\n" + "=" * 60)
        print("Conversion complete!")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Convert Descript Audio Codec (DAC) to GGUF format"
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        required=True,
        help="Output GGUF file path"
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        choices=[16000, 24000, 44100],
        default=44100,
        help="DAC sample rate (default: 44100)"
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["f32", "f16"],
        default="f16",
        help="Output data type (default: f16)"
    )

    args = parser.parse_args()

    # Create output directory if needed
    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    # Run conversion
    try:
        converter = DACConverter(args.output_path, args.sample_rate, args.dtype)
        converter.convert()
    except Exception as e:
        print(f"\nError during conversion: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
