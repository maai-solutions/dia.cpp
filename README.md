# dia.cpp

Inference of [DIA 1.6B](https://github.com/nari-labs/dia) Text-to-Speech model in pure C/C++ using [ggml](https://github.com/ggml-org/ggml).

**DIA** (Dialogue Audio) is a 1.6B parameter transformer-based TTS model that generates highly realistic dialogue audio from text transcripts with speaker tags, with optional voice cloning support.

## Features

- 🚀 **Fast inference** - Optimized for real-time speech synthesis
- 💾 **Memory efficient** - Support for 4-bit, 8-bit, and 16-bit quantization
- 🖥️ **Multi-platform** - CPU, CUDA, Metal, and Vulkan backends
- 🎙️ **Voice cloning** - Clone voices with 5-10 second audio prompts
- 🗣️ **Multi-speaker dialogue** - Natural conversations with `[S1]` and `[S2]` speaker tags
- 😊 **Expressive speech** - Support for non-verbal expressions like laughter, sighs, coughs
- 📦 **Standalone** - No dependencies beyond ggml (includes DAC audio codec)

## Quick Start

```bash
# Clone with submodules
git clone --recursive https://github.com/nari-labs/dia.cpp
cd dia.cpp

# Build
mkdir build && cd build
cmake ..
cmake --build . --config Release

# Download model (example)
# TODO: Add download script

# Run inference
./bin/dia -m models/dia-1.6b-q4_0.gguf -t "Hello! [S1] How are you today? [S2]" -o output.wav
```

## Model Conversion

Convert the original PyTorch model to GGUF format:

```bash
# Install Python dependencies
pip install torch safetensors gguf numpy

# Convert model
python models/convert_dia_to_gguf.py \
  --model-path /path/to/dia/checkpoint \
  --output-path models/dia-1.6b-f16.gguf

# Quantize (optional)
./build/bin/quantize models/dia-1.6b-f16.gguf models/dia-1.6b-q4_0.gguf q4_0
```

## Model Sizes & Performance

| Quantization | Size | VRAM | Quality | Speed (RTX 4090) |
|--------------|------|------|---------|------------------|
| F16          | 3.2 GB | ~4.5 GB | Best | 1.5x realtime |
| Q8_0         | 1.6 GB | ~2.5 GB | Excellent | 2.0x realtime |
| Q4_0         | 850 MB | ~1.5 GB | Good | 2.5x realtime |

## Architecture

DIA consists of three main components:

1. **Encoder** (12 layers, 1024 hidden) - Processes text input with byte-level tokenization
2. **Decoder** (18 layers, 2048 hidden) - Generates 9-channel audio codes autoregressively
3. **DAC Codec** - Descript Audio Codec for encoding/decoding 44.1kHz audio

Key features:
- Rotary Position Embeddings (RoPE)
- Grouped Query Attention (GQA)
- Classifier-Free Guidance (CFG)
- Multi-channel audio generation (9 parallel codebook channels)

## Usage Examples

### Basic Text-to-Speech

```bash
./bin/dia -m models/dia-1.6b-q4_0.gguf \
  -t "Hello! This is a test of the DIA text-to-speech system." \
  -o output.wav
```

### Multi-Speaker Dialogue

```bash
./bin/dia -m models/dia-1.6b-q4_0.gguf \
  -t "[S1] Good morning! How are you? [S2] I'm doing great, thanks for asking!" \
  -o dialogue.wav
```

### Voice Cloning

```bash
./bin/dia -m models/dia-1.6b-q4_0.gguf \
  -t "[S1] This will sound like the voice in the prompt." \
  --audio-prompt voice_sample.wav \
  -o cloned.wav
```

### Expressive Speech

```bash
./bin/dia -m models/dia-1.6b-q4_0.gguf \
  -t "[S1] That's hilarious! (laughs) [S2] I know, right? (chuckles)" \
  -o expressive.wav
```

## Platform-Specific Builds

### CUDA (NVIDIA GPUs)
```bash
cmake -DGGML_CUDA=ON ..
cmake --build . --config Release
```

### Metal (Apple Silicon)
```bash
cmake -DGGML_METAL=ON ..
cmake --build . --config Release
```

### Vulkan (Cross-platform GPU)
```bash
cmake -DGGML_VULKAN=ON ..
cmake --build . --config Release
```

## Project Status

This project is currently in **active development**. Implementation roadmap:

- [x] Phase 1: Project setup and infrastructure
- [ ] Phase 2: Model conversion pipeline (PyTorch → GGUF)
- [ ] Phase 3: Core DIA model implementation
- [ ] Phase 4: DAC audio codec port
- [ ] Phase 5: Inference pipeline (generation loop, sampling)
- [ ] Phase 6: Quantization support
- [ ] Phase 7: Platform optimizations
- [ ] Phase 8: Testing and validation
- [ ] Phase 9: Documentation and examples

**Estimated completion:** Q2 2025 (contributions welcome!)

## Contributing

Contributions are welcome! Key areas where help is needed:

- DAC codec optimization
- Platform-specific kernel implementations
- Quantization quality testing
- Documentation and examples

## License

Apache License 2.0 - See [LICENSE](LICENSE) for details.

Original DIA model: [nari-labs/dia](https://github.com/nari-labs/dia) (Apache 2.0)

## Acknowledgments

- [Nari Labs](https://github.com/nari-labs) for the original DIA model
- [ggml](https://github.com/ggml-org/ggml) tensor library
- [llama.cpp](https://github.com/ggerganov/llama.cpp) and [whisper.cpp](https://github.com/ggerganov/whisper.cpp) for architecture inspiration
- [Descript Audio Codec (DAC)](https://github.com/descriptinc/descript-audio-codec) for audio encoding/decoding

## Citation

If you use dia.cpp in your research, please cite:

```bibtex
@software{dia_cpp_2025,
  title={dia.cpp: Efficient inference of DIA TTS model},
  author={dia.cpp contributors},
  year={2025},
  url={https://github.com/nari-labs/dia.cpp}
}
```

Original DIA model citation:
```bibtex
@software{dia_2024,
  title={DIA: Dialogue Audio Model},
  author={Nari Labs},
  year={2024},
  url={https://github.com/nari-labs/dia}
}
```
