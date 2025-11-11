# Model Conversion Guide

This guide explains how to convert the DIA 1.6B TTS model from PyTorch to GGUF format for use with dia.cpp.

## Prerequisites

```bash
pip install torch safetensors gguf numpy huggingface-hub
```

## Step 1: Download the Original Model

```bash
# Download from Hugging Face
huggingface-cli download nari-labs/Dia-1.6B-0626 --local-dir ./dia-pytorch
```

Or use the Python API:

```python
from huggingface_hub import snapshot_download
snapshot_download("nari-labs/Dia-1.6B-0626", local_dir="./dia-pytorch")
```

## Step 2: Convert to GGUF (F16)

```bash
python convert_dia_to_gguf.py \
  --model-path ./dia-pytorch \
  --output-path ./dia-1.6b-f16.gguf \
  --dtype f16
```

This will create a ~3.2GB GGUF file with 16-bit floating point weights.

## Step 3: Quantize (Optional)

For smaller model sizes and faster inference:

### Q4_0 (4-bit, ~850MB)
```bash
../build/bin/quantize dia-1.6b-f16.gguf dia-1.6b-q4_0.gguf q4_0
```

### Q8_0 (8-bit, ~1.6GB)
```bash
../build/bin/quantize dia-1.6b-f16.gguf dia-1.6b-q8_0.gguf q8_0
```

## Step 4: Convert DAC Audio Codec

The Descript Audio Codec must be converted separately:

```bash
python convert_dac_to_gguf.py \
  --output-path ./dac_44khz.gguf
```

This will download and convert the DAC model from the official repository.

## Conversion Details

### DIA Model Structure

The conversion script maps PyTorch tensors to GGUF format:

**Encoder (12 layers)**:
- `encoder.embed.weight` → `encoder.token_embd.weight`
- `encoder.layers.{N}.self_attn.q_proj.weight` → `encoder.blk.{N}.attn_q.weight`
- `encoder.layers.{N}.self_attn.k_proj.weight` → `encoder.blk.{N}.attn_k.weight`
- `encoder.layers.{N}.self_attn.v_proj.weight` → `encoder.blk.{N}.attn_v.weight`
- `encoder.layers.{N}.self_attn.o_proj.weight` → `encoder.blk.{N}.attn_output.weight`
- `encoder.layers.{N}.mlp.gate_proj.weight` → `encoder.blk.{N}.ffn_gate.weight`
- `encoder.layers.{N}.mlp.up_proj.weight` → `encoder.blk.{N}.ffn_up.weight`
- `encoder.layers.{N}.mlp.down_proj.weight` → `encoder.blk.{N}.ffn_down.weight`
- `encoder.layers.{N}.input_layernorm.weight` → `encoder.blk.{N}.attn_norm.weight`
- `encoder.layers.{N}.post_attention_layernorm.weight` → `encoder.blk.{N}.ffn_norm.weight`
- `encoder.norm.weight` → `encoder.norm.weight`

**Decoder (18 layers)**:
- `decoder.embeds.{C}.weight` → `decoder.token_embd.{C}.weight` (9 channels)
- Similar structure to encoder with additional cross-attention layers
- `decoder.output.weight` → `decoder.output.weight` (shape: [hidden, 9, vocab])

### Metadata

The GGUF file includes configuration metadata:

```yaml
general.architecture: dia
general.name: Dia-1.6B
dia.encoder.hidden_size: 1024
dia.encoder.layers: 12
dia.encoder.heads: 16
dia.encoder.kv_heads: 16
dia.encoder.intermediate_size: 4096
dia.encoder.vocab_size: 256
dia.decoder.hidden_size: 2048
dia.decoder.layers: 18
dia.decoder.heads: 16
dia.decoder.kv_heads: 4
dia.decoder.intermediate_size: 8192
dia.decoder.vocab_size: 1028
dia.decoder.num_channels: 9
dia.audio.sample_rate: 44100
dia.rope.freq_base: 10000.0
dia.rms_norm_eps: 1e-6
```

## Validation

After conversion, validate the model:

```bash
# Test basic generation
../build/bin/dia -m dia-1.6b-f16.gguf -t "[S1] Hello world" -o test.wav

# Run validation script (compares against PyTorch)
python validate_conversion.py \
  --pytorch-path ./dia-pytorch \
  --gguf-path ./dia-1.6b-f16.gguf
```

The validation script will:
1. Load both PyTorch and GGUF models
2. Run inference on test inputs
3. Compare outputs (should match within 1e-3 tolerance for F16)

## Troubleshooting

### "Tensor shape mismatch"
- Verify you're using the correct version of the DIA model (1.6B, not another size)
- Check that all layers are properly named in the conversion script

### "Out of memory during conversion"
- The conversion requires ~10GB RAM for the F16 model
- Close other applications or use a machine with more RAM

### "Quantized model quality is poor"
- Q4_0 may have noticeable quality degradation for TTS
- Try Q8_0 for better quality/size balance
- Keep DAC codec at F16 (audio quality critical)

## Advanced: Custom Quantization

For fine-grained control, edit the quantization strategy:

```python
# In convert_dia_to_gguf.py
quantization_map = {
    "encoder.token_embd": "f16",  # Embeddings stay F16
    "*.attn_q": "q8_0",           # Attention Q/K/V at Q8
    "*.attn_k": "q8_0",
    "*.attn_v": "q8_0",
    "*.ffn_*": "q4_0",            # FFN can be Q4
    "decoder.output": "q8_0",     # Output projection Q8
}
```

## Next Steps

Once you have the converted model:

1. Test with simple examples (examples/simple.cpp)
2. Benchmark performance (examples/benchmark.cpp)
3. Try voice cloning (examples/voice_clone.cpp)
4. Experiment with different quantization levels

For issues or questions, please open an issue on GitHub.
