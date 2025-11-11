# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**dia.cpp** is a C/C++ implementation of the DIA 1.6B TTS (Text-to-Speech) model using the ggml tensor library. It ports the PyTorch-based DIA model to enable efficient inference on CPU and GPU platforms without Python dependencies.

**Current Status**: Phase 3 complete (33% done). Core transformer architecture implemented, model conversion scripts ready, DAC codec and inference pipeline pending.

## Build Commands

### Initial Setup
```bash
# Initialize ggml submodule (REQUIRED - will fail without this)
git submodule update --init --recursive

# Standard build
mkdir build && cd build
cmake ..
cmake --build . --config Release
```

### Platform-Specific Builds
```bash
# CUDA (NVIDIA GPUs)
cmake -DGGML_CUDA=ON ..

# Metal (Apple Silicon) - auto-enabled on macOS
cmake -DGGML_METAL=ON ..

# Vulkan (cross-platform GPU)
cmake -DGGML_VULKAN=ON ..
```

### Model Conversion
```bash
# Convert PyTorch model to GGUF
cd models
pip install -r requirements.txt
python convert_dia_to_gguf.py --model-path /path/to/pytorch --output-path dia-1.6b-f16.gguf

# Convert DAC audio codec
python convert_dac_to_gguf.py --output-path dac_44khz.gguf

# Validate conversion
python validate_conversion.py --pytorch-path /path/to/pytorch --gguf-path dia-1.6b-f16.gguf
```

### Running (when inference is complete)
```bash
# Basic TTS
./build/bin/dia -m model.gguf -t "[S1] Hello world" -o output.wav

# Benchmarking
./build/bin/dia-benchmark model.gguf
```

## Architecture Overview

### Three-Component System

1. **Encoder** (12 layers, 1024 hidden)
   - Byte-level tokenization (256 vocab)
   - Processes text input with speaker tags `[S1]`, `[S2]`
   - Full multi-head attention (16 heads)
   - RoPE position embeddings, RMSNorm, SiLU-gated MLP

2. **Decoder** (18 layers, 2048 hidden)
   - **9-channel architecture** (unique to DIA)
   - Generates 9 parallel audio codebook codes per timestep
   - Grouped Query Attention (16:4 ratio) for efficiency
   - Cross-attention to encoder output
   - Delay pattern [0,8,9,10,11,12,13,14,15] offsets channels

3. **DAC Audio Codec** (44.1kHz)
   - Descript Audio Codec for audio encoding/decoding
   - 9 codebooks × 1024 entries
   - Convolutional encoder/decoder architecture

### Code Organization

```
src/
├── dia.h/cpp              # Public API, model loading
├── dia_gguf.cpp           # GGUF file format handling
├── dia_model.h/cpp        # Encoder/decoder architecture (COMPLETE)
├── dia_ops.h/cpp          # Primitives: RoPE, RMSNorm, SiLU, GQA (COMPLETE)
├── dia_attention.h/cpp    # Self/cross-attention, KV cache (COMPLETE)
├── dia_audio.h/cpp        # Delay patterns, resampling (COMPLETE)
├── dia_tokenizer.h/cpp    # Byte-level tokenization (TODO)
└── dac.h/cpp              # DAC codec implementation (TODO)

models/
├── convert_dia_to_gguf.py    # PyTorch → GGUF converter (COMPLETE)
├── convert_dac_to_gguf.py    # DAC → GGUF converter (COMPLETE)
└── validate_conversion.py    # Validation tool (COMPLETE)

examples/
├── main.cpp              # Full CLI tool with all options
├── simple.cpp            # Minimal TTS example
├── voice_clone.cpp       # Voice cloning example
├── benchmark.cpp         # Performance testing
└── quantize.cpp          # Quantization tool (skeleton)
```

## Key Design Patterns

### 1. Multi-Channel Audio Generation
DIA generates 9 audio codes simultaneously per timestep (unique architecture):
- 9 separate embedding tables are summed for decoder input
- Delay pattern staggers channels: `[0,8,9,10,11,12,13,14,15]`
- Output logits are shaped `[batch, 9, vocab_size]`
- Each channel can condition on previously generated channels

**Functions**: `dia_apply_delay_pattern()`, `dia_revert_delay_pattern()` in `dia_audio.cpp`

### 2. KV Cache Strategy
Dual KV caching for efficiency:
- **Encoder KV cache**: Computed once, reused for all decoder steps
- **Decoder self-attention KV cache**: Grows incrementally during generation
- **Decoder cross-attention KV cache**: Points to encoder cache

**Implementation**: `dia_self_attention()`, `dia_cross_attention()` in `dia_attention.cpp`

### 3. Grouped Query Attention (GQA)
Decoder uses 16 query heads but only 4 KV heads (16:4 ratio):
- KV heads are repeated 4× to match query heads
- Reduces memory and compute for KV cache
- Cross-attention uses full MHA (16:16)

**Function**: `dia_repeat_kv()` in `dia_ops.cpp`

### 4. Pre-Norm Transformer Architecture
All layers use pre-normalization:
```
x = x + attention(RMSNorm(x))
x = x + mlp(RMSNorm(x))
```
Not post-norm. This affects layer implementation order.

### 5. GGML Tensor Graph Building
Operations build compute graphs, not execute immediately:
```cpp
// This builds a graph node, doesn't compute
struct ggml_tensor* y = ggml_mul_mat(ctx, weight, x);

// Computation happens later via ggml_graph_compute()
```

## Critical Implementation Details

### Tensor Name Mapping (PyTorch → GGUF)
When implementing model loading, use this mapping:
- `encoder.layers.{N}.self_attn.q_proj` → `encoder.blk.{N}.attn_q.weight`
- `decoder.embeds.{C}.weight` → `decoder.token_embd.{C}.weight` (9 channels)
- `decoder.layers.{N}.cross_attn.*` → `decoder.blk.{N}.cross_attn_*.weight`

See `models/convert_dia_to_gguf.py:map_tensor_name()` for complete mapping.

### Delay Pattern Usage
When generating:
1. Model predicts 9 codes per timestep
2. Apply delay pattern before feeding to next step
3. Each channel sees previous channel's code from N steps ago
4. After generation, revert pattern to align all channels

**Critical**: Don't apply delay during encoder, only during decoder generation.

### Speaker Tag Tokenization
- `[S1]` → byte `0x01`
- `[S2]` → byte `0x02`
- Rest of text → UTF-8 bytes (0x00-0xFF)
- Vocab size: 256 (byte-level)

### RoPE Configuration
- Base frequency: 10000.0
- Applied to both Q and K in attention
- Mode 0 (standard, not neox-style)
- Applied AFTER projection to Q/K, BEFORE attention scores

## Common Pitfalls

1. **Don't forget ggml submodule**: Project won't build without `git submodule update --init`

2. **Delay pattern is asymmetric**: Max delay is 15 steps. Output length = input length + 15.

3. **9-channel embeddings are summed**: All 9 embedding lookups are added together, not concatenated.

4. **GQA only in decoder self-attention**: Cross-attention uses full MHA (n_kv_heads = n_heads).

5. **Pre-norm, not post-norm**: RMSNorm comes BEFORE attention/MLP, not after.

6. **ggml tensors are immutable**: Operations create new tensors. Don't try to modify in-place.

7. **Weight transpose conventions**: Check if ggml_mul_mat expects transposed weights for your operation.

## Phase Status & Next Work

**Completed** (Phases 1-3, 33%):
- ✅ Build system, project structure
- ✅ Model conversion scripts (PyTorch → GGUF)
- ✅ Core transformer operations (RoPE, RMSNorm, attention, MLP)
- ✅ Encoder/decoder architecture (12+18 layers)
- ✅ Multi-channel handling, delay patterns
- ✅ GGUF loading infrastructure

**TODO** (Phases 4-9, 67%):
- ⏸️ **Phase 4**: DAC codec (1D conv, snake activation, vector quantization)
- ⏸️ **Phase 5**: Inference pipeline (tokenizer, generation loop, CFG sampling, audio I/O)
- ⏸️ **Phase 6**: Quantization (Q4_0, Q8_0 support)
- ⏸️ **Phase 7**: Platform optimizations (CUDA/Metal/Vulkan kernels)
- ⏸️ **Phase 8**: Testing & validation
- ⏸️ **Phase 9**: Documentation & release

**Immediate next steps**: Implement DAC encoder (1D convolution primitives) or text tokenizer (simpler, enables testing).

## Model Files

Expected file locations:
- `models/dia-1.6b-f16.gguf` - Main model (~3.2 GB)
- `models/dac_44khz.gguf` - Audio codec (~50-100 MB)

Download from Hugging Face: `nari-labs/Dia-1.6B-0626` (convert using scripts in `models/`)

## Testing Strategy

When implementing new features:
1. **Unit test** individual operations against known outputs
2. **Layer test** encoder/decoder layers with fixed inputs
3. **Integration test** full forward pass
4. **Validation test** compare against PyTorch DIA model (tolerance 1e-3 for F16)

Audio quality validation requires:
- Encode/decode roundtrip test with DAC
- Perceptual metrics (PESQ, MOS)
- Comparison with PyTorch-generated audio

## Reference Materials

- **Original DIA**: https://github.com/nari-labs/dia (PyTorch implementation)
- **GGML**: https://github.com/ggml-org/ggml (tensor library docs)
- **GGUF Format**: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- **DAC Codec**: https://github.com/descriptinc/descript-audio-codec
- **Architecture inspiration**: llama.cpp, whisper.cpp (similar ggml-based projects)

## Code Style

- **C API**: Pure C for public APIs (`dia.h`)
- **C++ internals**: Modern C++17 for implementation
- **Naming**: `snake_case` for C functions/variables
- **Headers**: Apache 2.0 license header on all files
- **Documentation**: Doxygen-style comments for public APIs
