# dia.cpp Project Status

**Last Updated**: 2025-11-11
**Current Phase**: Phase 1 (COMPLETED) → Phase 2 (NEXT)

## Overview

dia.cpp is a C/C++ implementation of the DIA 1.6B TTS model using the ggml tensor library. This document tracks the detailed implementation status across all phases.

## Phase Completion

| Phase | Status | Progress | Estimated Effort |
|-------|--------|----------|------------------|
| Phase 1: Setup | ✅ COMPLETED | 100% | 1 week |
| Phase 2: Conversion | 🔜 NEXT | 0% | 1-2 weeks |
| Phase 3: Core Model | ⏸️ PENDING | 0% | 3 weeks |
| Phase 4: DAC Codec | ⏸️ PENDING | 0% | 2 weeks |
| Phase 5: Inference | ⏸️ PENDING | 0% | 2 weeks |
| Phase 6: Quantization | ⏸️ PENDING | 0% | 1 week |
| Phase 7: Optimization | ⏸️ PENDING | 0% | 2 weeks |
| Phase 8: Testing | ⏸️ PENDING | 0% | 2 weeks |
| Phase 9: Polish | ⏸️ PENDING | 0% | 1 week |

**Total Estimated Timeline**: 14-15 weeks (3.5 months)

---

## Phase 1: Project Setup & Infrastructure ✅

**Status**: COMPLETED
**Completed**: 2025-11-11

### Deliverables

- [x] Repository structure created
- [x] CMakeLists.txt with platform detection and backend flags
- [x] Core header files (dia.h, dia_model.h, dia_ops.h, etc.)
- [x] Placeholder implementations for all modules
- [x] Example programs (main, simple, voice_clone, benchmark, quantize)
- [x] Documentation (README.md, LICENSE, CONTRIBUTING.md, CONVERT.md)
- [x] Build system configuration

### File Structure

```
dia.cpp/
├── README.md                  # Project overview
├── LICENSE                    # Apache 2.0 license
├── CONTRIBUTING.md            # Contribution guidelines
├── PROJECT_STATUS.md          # This file
├── CMakeLists.txt            # Build configuration
├── .gitignore                # Git ignore rules
├── .gitmodules               # GGML submodule
│
├── src/                      # Core implementation
│   ├── dia.h                 # Public API (COMPLETED)
│   ├── dia.cpp               # Main implementation (stub)
│   ├── dia_model.h/cpp       # Model architecture (stub)
│   ├── dia_ops.h/cpp         # Fundamental operations (stub)
│   ├── dia_attention.h/cpp   # Attention mechanisms (stub)
│   ├── dia_tokenizer.h/cpp   # Text tokenization (stub)
│   ├── dia_audio.h/cpp       # Audio utilities (stub)
│   └── dac.h/cpp             # DAC codec (stub)
│
├── examples/                 # Usage examples
│   ├── main.cpp              # CLI tool (COMPLETED)
│   ├── simple.cpp            # Simple example (COMPLETED)
│   ├── voice_clone.cpp       # Voice cloning (COMPLETED)
│   ├── benchmark.cpp         # Benchmarking (COMPLETED)
│   └── quantize.cpp          # Quantization tool (stub)
│
├── models/                   # Conversion scripts
│   └── CONVERT.md            # Conversion guide (COMPLETED)
│
└── tests/                    # Tests
    └── CMakeLists.txt        # Test build config (placeholder)
```

### Next Steps

1. Initialize ggml submodule
2. Verify project builds successfully
3. Begin Phase 2: Model conversion

---

## Phase 2: Model Conversion Pipeline 🔜

**Status**: NEXT UP
**Priority**: HIGH

### Todo

- [ ] Create `convert_dia_to_gguf.py` script
  - [ ] Extract weights from PyTorch checkpoint/safetensors
  - [ ] Map tensor names (PyTorch → GGUF naming)
  - [ ] Write GGUF file with metadata and weights
  - [ ] Support F16 and F32 output
- [ ] Create `convert_dac_to_gguf.py` script
  - [ ] Download DAC model from official source
  - [ ] Extract DAC encoder/decoder weights
  - [ ] Write DAC GGUF file
- [ ] Create `validate_conversion.py` script
  - [ ] Load PyTorch and GGUF models
  - [ ] Compare outputs on test inputs
  - [ ] Validate tensor shapes and values

### Dependencies

- Python packages: `torch`, `safetensors`, `gguf`, `numpy`, `huggingface-hub`
- Access to DIA model weights (Hugging Face)
- GGUF specification reference

### Success Criteria

- [ ] Can convert DIA PyTorch model to GGUF F16 format
- [ ] Can convert DAC model to GGUF format
- [ ] Validation shows tensor values match within 1e-5 for F32, 1e-3 for F16

---

## Phase 3: Core DIA Model Implementation

**Status**: PENDING
**Estimated Effort**: 3 weeks

### Phase 3.1: Fundamental Operations

- [ ] Implement RoPE (Rotary Position Embeddings)
- [ ] Implement RMSNorm
- [ ] Implement SiLU activation
- [ ] Implement GQA key/value repetition
- [ ] Unit tests for each operation

### Phase 3.2: Attention Mechanisms

- [ ] Implement self-attention with causal masking
- [ ] Implement cross-attention (encoder-decoder)
- [ ] Implement KV cache structure and management
- [ ] Support GQA (grouped query attention)
- [ ] Unit tests for attention

### Phase 3.3: Model Layers

- [ ] Implement DenseGeneral (generalized matmul)
- [ ] Implement MLP block with SiLU gating
- [ ] Implement Encoder layer
- [ ] Implement Decoder layer
- [ ] Assemble full Encoder (12 layers)
- [ ] Assemble full Decoder (18 layers)
- [ ] Implement GGUF model loading

### Phase 3.4: Multi-Channel Audio

- [ ] Implement 9-channel embedding tables
- [ ] Implement delay pattern application
- [ ] Implement delay pattern reversion
- [ ] Multi-channel logit projection [B,T,9,V]

---

## Phase 4: DAC Audio Codec Port

**Status**: PENDING
**Estimated Effort**: 2 weeks

### Phase 4.1: DAC Encoder

- [ ] Implement 1D convolution operations
- [ ] Implement Snake activation
- [ ] Implement residual blocks
- [ ] Implement vector quantization
- [ ] Test encoder on audio samples

### Phase 4.2: DAC Decoder

- [ ] Implement transposed convolution
- [ ] Implement upsampling layers
- [ ] Implement decoder residual blocks
- [ ] Test decoder reconstruction

### Phase 4.3: Validation

- [ ] End-to-end audio encode/decode test
- [ ] Compare with PyTorch DAC implementation
- [ ] Measure audio quality (PESQ, MOS)

---

## Phase 5: Inference Pipeline

**Status**: PENDING
**Estimated Effort**: 2 weeks

### Phase 5.1: Text Tokenizer

- [ ] Implement byte-level encoding
- [ ] Implement speaker tag replacement ([S1] → 0x01)
- [ ] Implement detokenization
- [ ] Unit tests

### Phase 5.2: Generation Loop

- [ ] Implement encoder forward pass
- [ ] Implement decoder autoregressive generation
- [ ] Implement Classifier-Free Guidance (CFG)
- [ ] Implement sampling (temperature, top-k, top-p)
- [ ] Implement EOS detection with delay patterns
- [ ] Audio prompt conditioning

### Phase 5.3: Audio I/O

- [ ] Implement WAV file loading
- [ ] Implement WAV file saving
- [ ] Audio resampling (if needed)
- [ ] Integration with DAC codec

---

## Phase 6: Quantization

**Status**: PENDING
**Estimated Effort**: 1 week

### Todo

- [ ] Implement Q4_0 quantization
- [ ] Implement Q4_1 quantization
- [ ] Implement Q8_0 quantization
- [ ] Define quantization strategy (which layers to quantize)
- [ ] Implement quantize tool
- [ ] Test quality vs size trade-offs
- [ ] Benchmark performance improvements

### Quantization Strategy

- Embeddings: F16 (small, quality-sensitive)
- Attention: Q8_0 (balanced)
- FFN: Q4_0/Q4_1 (largest component)
- DAC codec: F16 (audio quality critical)

---

## Phase 7: Platform Optimizations

**Status**: PENDING
**Estimated Effort**: 2 weeks

### CPU Backend

- [ ] AVX2/AVX-512 SIMD kernels
- [ ] ARM NEON kernels
- [ ] Multi-threading with OpenMP
- [ ] Benchmark CPU performance

### CUDA Backend

- [ ] cuBLAS integration
- [ ] Custom fused kernels (RoPE + attention)
- [ ] Memory management optimization
- [ ] Benchmark CUDA performance

### Metal Backend

- [ ] Metal Performance Shaders integration
- [ ] Custom Metal kernels
- [ ] Benchmark Apple Silicon performance

### Vulkan Backend

- [ ] Vulkan compute shaders
- [ ] Cross-platform GPU support
- [ ] Benchmark Vulkan performance

---

## Phase 8: Testing & Validation

**Status**: PENDING
**Estimated Effort**: 2 weeks

### Unit Tests

- [ ] Tokenizer tests
- [ ] Audio utilities tests
- [ ] Operation tests (RoPE, RMSNorm, etc.)
- [ ] Attention tests

### Integration Tests

- [ ] Model loading tests
- [ ] Generation pipeline tests
- [ ] DAC encode/decode tests
- [ ] End-to-end TTS tests

### Validation Tests

- [ ] Compare outputs vs PyTorch (F16, Q8, Q4)
- [ ] Audio quality metrics (MOS, PESQ)
- [ ] Cross-platform validation
- [ ] Performance benchmarks

### Test Coverage

- Target: 80%+ code coverage
- All public APIs must have tests
- Critical paths must have validation against PyTorch

---

## Phase 9: Documentation & Release

**Status**: PENDING
**Estimated Effort**: 1 week

### Documentation

- [ ] API reference documentation
- [ ] Usage examples (expand current examples)
- [ ] Platform-specific build guides
- [ ] Troubleshooting guide
- [ ] Performance tuning guide

### Release Prep

- [ ] Final code cleanup
- [ ] Performance benchmarks (publish results)
- [ ] Pre-converted models (upload to Hugging Face)
- [ ] Release notes
- [ ] GitHub release (v0.1.0)

### Community

- [ ] Set up issue templates
- [ ] Set up discussion forums
- [ ] Create contribution guide (DONE)
- [ ] Set up CI/CD pipeline

---

## Known Issues & Limitations

### Current

- [ ] ggml submodule not yet initialized
- [ ] No actual implementation yet (all stubs)

### Future Considerations

- [ ] Model size variants (support smaller/larger DIA models if released)
- [ ] Alternative audio codecs (beyond DAC)
- [ ] Streaming inference (real-time TTS)
- [ ] Python bindings
- [ ] Web assembly (WASM) support
- [ ] Mobile deployment (iOS/Android)

---

## Performance Targets

### Inference Speed (RTX 4090)

- F16: 1.5x realtime or better
- Q8_0: 2.0x realtime or better
- Q4_0: 2.5x realtime or better

### Memory Usage

- F16: ~4.5 GB VRAM
- Q8_0: ~2.5 GB VRAM
- Q4_0: ~1.5 GB VRAM

### Quality

- F16: Match PyTorch quality (MOS diff < 0.1)
- Q8_0: Minimal degradation (MOS diff < 0.2)
- Q4_0: Acceptable for most uses (MOS diff < 0.3)

---

## Resources & References

### DIA Model

- Original repo: https://github.com/nari-labs/dia
- Paper: (TBD when published)
- Hugging Face: https://huggingface.co/nari-labs/Dia-1.6B-0626

### GGML Ecosystem

- GGML: https://github.com/ggml-org/ggml
- llama.cpp: https://github.com/ggerganov/llama.cpp
- whisper.cpp: https://github.com/ggerganov/whisper.cpp
- GGUF spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

### Audio Codec

- DAC: https://github.com/descriptinc/descript-audio-codec

---

## Contact & Support

- Issues: https://github.com/nari-labs/dia.cpp/issues
- Discussions: https://github.com/nari-labs/dia.cpp/discussions

---

**This is a living document and will be updated as the project progresses.**
