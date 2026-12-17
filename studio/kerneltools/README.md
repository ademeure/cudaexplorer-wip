# kerneltools

Shared GPU kernel tooling library providing:

- **SASS editor (`kerneltools.sassedit`)**: cubin parsing, control-flow and register-budget verification, safe instruction scheduling checks, and guarded A/B kernel editing.
- **SASS composer (`kerneltools.compose`)**: verified persistent-kernel composition from compiled cubin functions.
- **Seeds & numerics (`kerneltools.seed_mix`, `kerneltools.seed_patterns`, `kerneltools.quantize`)**: deterministic buffer seeding (`libkbox_seedmix.so`) and precision helpers.
- **Toolchain & GPU metadata (`kerneltools.cuda_toolchain`, `kerneltools.gpu_catalog`)**: NVRTC/ptxas/nvdisasm identity verification and GPU architecture specifications.

## Building & Testing

```bash
make -C studio/kerneltools all          # builds libkbox_seedmix.so
uv run tests/extra.py extra-tests/kerneltools
```

Use the package from its path (`studio/kerneltools/python` on `PYTHONPATH`), never install it by name,
because the PyPI name `kerneltools` belongs to someone else. The composer's differential fuzzer is described in
[docs/COMPOSE_FUZZ.md](docs/COMPOSE_FUZZ.md).

## License

MIT — see [LICENSE](LICENSE).
