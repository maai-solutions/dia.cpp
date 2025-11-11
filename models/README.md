# DIA Model Conversion Scripts

This directory contains scripts for converting DIA 1.6B TTS model and DAC audio codec from PyTorch to GGUF format for use with dia.cpp.

## Installation

Install required Python packages:

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Convert DIA Model

**Download and convert from Hugging Face:**

```bash
python convert_dia_to_gguf.py \
  --model-path ./dia-pytorch \
  --output-path ./dia-1.6b-f16.gguf \
  --download \
  --hf-repo nari-labs/Dia-1.6B-0626
```

**Convert from local PyTorch model:**

```bash
python convert_dia_to_gguf.py \
  --model-path /path/to/dia/checkpoint \
  --output-path ./dia-1.6b-f16.gguf \
  --dtype f16
```

### 2. Convert DAC Audio Codec

```bash
python convert_dac_to_gguf.py \
  --output-path ./dac_44khz.gguf \
  --sample-rate 44100
```

The DAC model will be automatically downloaded from the official repository.

### 3. Validate Conversion

```bash
python validate_conversion.py \
  --pytorch-path ./dia-pytorch \
  --gguf-path ./dia-1.6b-f16.gguf \
  --tolerance 1e-3
```

This compares tensor values between PyTorch and GGUF formats to ensure correctness.

## Scripts Overview

### convert_dia_to_gguf.py

Converts DIA model from PyTorch to GGUF format.

**Options:**
- `--model-path PATH` - Path to PyTorch model directory (required)
- `--output-path PATH` - Output GGUF file path (required)
- `--dtype {f32,f16}` - Output data type (default: f16)
- `--download` - Download model from Hugging Face if not found
- `--hf-repo REPO` - Hugging Face repository ID (default: nari-labs/Dia-1.6B-0626)

**Example:**
```bash
python convert_dia_to_gguf.py \
  --model-path ./dia-pytorch \
  --output-path ./dia-1.6b-f16.gguf \
  --dtype f16
```

**Output:**
- `dia-1.6b-f16.gguf` - ~3.2 GB GGUF file with F16 weights

### convert_dac_to_gguf.py

Converts DAC audio codec to GGUF format.

**Options:**
- `--output-path PATH` - Output GGUF file path (required)
- `--sample-rate {16000,24000,44100}` - DAC sample rate (default: 44100)
- `--dtype {f32,f16}` - Output data type (default: f16)

**Example:**
```bash
python convert_dac_to_gguf.py \
  --output-path ./dac_44khz.gguf \
  --sample-rate 44100 \
  --dtype f16
```

**Output:**
- `dac_44khz.gguf` - ~50-100 MB GGUF file with DAC codec

### validate_conversion.py

Validates GGUF conversion against PyTorch reference.

**Options:**
- `--pytorch-path PATH` - Path to PyTorch model directory (required)
- `--gguf-path PATH` - Path to GGUF model file (required)
- `--tolerance FLOAT` - Maximum allowed difference (default: 1e-3)

**Example:**
```bash
python validate_conversion.py \
  --pytorch-path ./dia-pytorch \
  --gguf-path ./dia-1.6b-f16.gguf \
  --tolerance 1e-3
```

**Output:**
- Comparison report showing matches/mismatches
- Exit code 0 if all tensors match, 1 otherwise

## Model Structure

### DIA Model

The DIA model consists of:

1. **Encoder** (12 layers)
   - Token embeddings: 256 vocab (byte-level)
   - Hidden size: 1024
   - Attention heads: 16
   - Intermediate size: 4096

2. **Decoder** (18 layers)
   - Token embeddings: 9 channels × 1028 vocab
   - Hidden size: 2048
   - Attention heads: 16 (self), 4 KV heads (GQA)
   - Cross-attention to encoder
   - Intermediate size: 8192

3. **Total Parameters**: ~1.6 billion

### DAC Codec

The DAC codec consists of:

1. **Encoder**
   - Convolutional encoder with residual blocks
   - Downsampling rates: [8, 8, 8, 8]
   - Vector quantization: 9 codebooks × 1024 entries

2. **Decoder**
   - Transposed convolutional decoder
   - Upsampling rates: [8, 8, 8, 8]
   - Generates 44.1kHz audio

## Tensor Name Mapping

The conversion scripts map PyTorch tensor names to GGUF format:

### Encoder

| PyTorch | GGUF |
|---------|------|
| `encoder.embed.weight` | `encoder.token_embd.weight` |
| `encoder.layers.{N}.self_attn.q_proj.weight` | `encoder.blk.{N}.attn_q.weight` |
| `encoder.layers.{N}.mlp.gate_proj.weight` | `encoder.blk.{N}.ffn_gate.weight` |
| `encoder.norm.weight` | `encoder.norm.weight` |

### Decoder

| PyTorch | GGUF |
|---------|------|
| `decoder.embeds.{C}.weight` | `decoder.token_embd.{C}.weight` |
| `decoder.layers.{N}.self_attn.q_proj.weight` | `decoder.blk.{N}.attn_q.weight` |
| `decoder.layers.{N}.cross_attn.q_proj.weight` | `decoder.blk.{N}.cross_attn_q.weight` |
| `decoder.layers.{N}.mlp.gate_proj.weight` | `decoder.blk.{N}.ffn_gate.weight` |
| `decoder.norm.weight` | `decoder.norm.weight` |
| `decoder.output.weight` | `decoder.output.weight` |

Full mapping details in `CONVERT.md`.

## Expected File Sizes

| Format | Size | Description |
|--------|------|-------------|
| DIA F32 | ~6.4 GB | Full precision (reference) |
| DIA F16 | ~3.2 GB | Half precision (recommended) |
| DIA Q8_0 | ~1.6 GB | 8-bit quantized (Phase 6) |
| DIA Q4_0 | ~850 MB | 4-bit quantized (Phase 6) |
| DAC F16 | ~50-100 MB | Audio codec |

## Troubleshooting

### "Config not found"
- Ensure the model directory contains `config.json`
- Check that you're pointing to the model directory, not a weights file

### "Tensor shape mismatch"
- Verify you're using the correct DIA model version (1.6B)
- Check the model wasn't modified or fine-tuned with different architecture

### "Out of memory"
- Conversion requires ~10 GB RAM for F16
- Close other applications or use a machine with more RAM
- Consider converting to F32 first on a larger machine, then quantize

### "GGUF library not found"
```bash
pip install gguf
```

### "Validation fails with large differences"
- F16 tolerance should be ~1e-3
- F32 tolerance can be ~1e-5
- Small differences are expected due to floating point precision

## Next Steps

After conversion:

1. **Quantize** (optional, Phase 6):
   ```bash
   ../build/bin/quantize dia-1.6b-f16.gguf dia-1.6b-q4_0.gguf q4_0
   ```

2. **Test with dia.cpp**:
   ```bash
   ../build/bin/dia -m dia-1.6b-f16.gguf -t "[S1] Hello world" -o test.wav
   ```

3. **Benchmark**:
   ```bash
   ../build/bin/dia-benchmark dia-1.6b-f16.gguf
   ```

## Contributing

Found an issue with the conversion scripts? Please report it on GitHub:
https://github.com/nari-labs/dia.cpp/issues

## References

- DIA Model: https://github.com/nari-labs/dia
- GGUF Format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- DAC Codec: https://github.com/descriptinc/descript-audio-codec
