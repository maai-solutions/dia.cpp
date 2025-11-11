# Contributing to dia.cpp

Thank you for your interest in contributing to dia.cpp! This document provides guidelines and information for contributors.

## Project Status

dia.cpp is currently in **active development** (Phase 1 completed). The project aims to provide efficient inference of the DIA 1.6B TTS model using ggml.

### Current Progress

- ✅ Phase 1: Project setup and infrastructure (COMPLETED)
- ⏳ Phase 2: Model conversion pipeline (IN PROGRESS)
- 🔜 Phase 3-9: Core implementation, DAC codec, inference, optimization

## Development Setup

### Prerequisites

- CMake 3.14+
- C++17 compatible compiler (GCC 8+, Clang 10+, MSVC 2019+)
- Git with submodules support

### Building from Source

```bash
# Clone with submodules
git clone --recursive https://github.com/nari-labs/dia.cpp
cd dia.cpp

# Build
mkdir build && cd build
cmake ..
cmake --build . --config Release

# Run tests (when available)
ctest
```

### Platform-Specific Builds

**CUDA (NVIDIA GPUs)**:
```bash
cmake -DGGML_CUDA=ON ..
```

**Metal (Apple Silicon)**:
```bash
cmake -DGGML_METAL=ON ..
```

**Vulkan (Cross-platform GPU)**:
```bash
cmake -DGGML_VULKAN=ON ..
```

## How to Contribute

### Areas Where Help is Needed

1. **Core Implementation** (Phases 3-5)
   - Fundamental operations (RoPE, RMSNorm, attention)
   - DIA model layers (encoder, decoder, MLP)
   - DAC audio codec port
   - Generation pipeline

2. **Optimization** (Phase 7)
   - Platform-specific kernels (CUDA, Metal, Vulkan)
   - SIMD optimizations (AVX2, NEON)
   - Memory efficiency improvements

3. **Testing & Validation** (Phase 8)
   - Unit tests for components
   - Integration tests
   - Quality validation against PyTorch
   - Cross-platform testing

4. **Documentation**
   - API documentation
   - Usage examples
   - Platform-specific guides
   - Troubleshooting guides

### Code Style

- **C/C++ Style**: Follow existing code style in the repository
- **Naming**: Use snake_case for C APIs, camelCase acceptable for C++ internals
- **Comments**: Document complex algorithms and non-obvious design decisions
- **Headers**: All source files should have Apache 2.0 license header

Example:
```cpp
/**
 * file_name.cpp - Brief description
 *
 * Copyright (c) 2025 dia.cpp contributors
 * Licensed under the Apache License 2.0
 */
```

### Pull Request Process

1. **Fork** the repository
2. **Create a branch** for your feature/fix: `git checkout -b feature/my-feature`
3. **Make your changes** with clear, atomic commits
4. **Test your changes** (run existing tests, add new ones if needed)
5. **Update documentation** if you change APIs or behavior
6. **Submit a PR** with a clear description of changes

### Commit Messages

Use clear, descriptive commit messages:

```
Add RoPE implementation for encoder

- Implement rotary position embeddings
- Support both encoder and decoder contexts
- Add unit tests for RoPE computation
```

## Architecture Overview

### Core Components

```
dia.cpp/
├── src/
│   ├── dia.h/cpp            # Main API
│   ├── dia_model.h/cpp      # Model architecture
│   ├── dia_ops.h/cpp        # Operations (RoPE, RMSNorm, etc.)
│   ├── dia_attention.h/cpp  # Attention mechanisms
│   ├── dia_tokenizer.h/cpp  # Text tokenization
│   ├── dia_audio.h/cpp      # Audio utilities
│   └── dac.h/cpp            # DAC codec
├── examples/               # Usage examples
├── models/                 # Conversion scripts
└── tests/                  # Unit & integration tests
```

### Key Design Principles

1. **Clean C API**: Primary API is pure C for maximum compatibility
2. **ggml Integration**: Leverage ggml's tensor operations and platform backends
3. **Memory Efficiency**: Minimize allocations, support quantization
4. **Platform Portability**: Write generic code, optimize per-platform selectively

### Implementation Priorities

When implementing features, follow this priority order:

1. **Correctness**: Implementation must match PyTorch reference
2. **Completeness**: Implement full feature set before optimizing
3. **Performance**: Optimize hot paths after correctness is validated
4. **Documentation**: Document as you implement

## Testing Guidelines

### Unit Tests

Test individual components in isolation:

```cpp
// tests/test_tokenizer.cpp
void test_speaker_tags() {
    uint8_t* tokens = NULL;
    size_t num_tokens = 0;

    dia_tokenize("[S1] Hello [S2] World", &tokens, &num_tokens);

    assert(tokens[0] == DIA_TOKEN_S1);
    // ... more assertions
}
```

### Integration Tests

Test end-to-end workflows:

```cpp
// tests/test_generation.cpp
void test_simple_generation() {
    dia_model_t* model = dia_load_model("test_model.gguf");
    // ... test generation pipeline
}
```

### Validation Tests

Compare against PyTorch reference:

```python
# tests/validate_against_pytorch.py
def test_encoder_output():
    # Load both models
    # Run same input through both
    # Assert outputs match within tolerance
```

## Performance Benchmarking

When optimizing, always measure:

```bash
# Run benchmarks before changes
./build/bin/dia-benchmark model.gguf > before.txt

# Make your changes

# Run benchmarks after changes
./build/bin/dia-benchmark model.gguf > after.txt

# Compare
diff before.txt after.txt
```

## Documentation Standards

### Code Documentation

Use Doxygen-style comments for public APIs:

```c
/**
 * Load model from GGUF file
 * @param path Path to .gguf model file
 * @return Model handle or NULL on error
 */
dia_model_t* dia_load_model(const char* path);
```

### README Updates

When adding features, update README.md with:
- Feature description
- Usage examples
- Configuration options

## Communication

- **Issues**: Report bugs, request features, ask questions
- **Discussions**: Design discussions, architecture decisions
- **Pull Requests**: Code contributions with clear descriptions

## Code Review Process

All contributions go through code review:

1. **Automated checks**: Style, build, tests must pass
2. **Manual review**: Maintainer reviews design and implementation
3. **Feedback**: Address review comments
4. **Approval**: Maintainer approves and merges

## License

By contributing, you agree that your contributions will be licensed under the Apache License 2.0.

## Questions?

If you have questions:
- Open an issue with the "question" label
- Start a discussion in GitHub Discussions
- Check existing documentation and issues first

## Acknowledgments

Contributors will be acknowledged in:
- README.md contributors section
- Release notes
- Project documentation

Thank you for contributing to dia.cpp! 🎉
