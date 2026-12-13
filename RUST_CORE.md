# Rust EvidenceCore

`evidence_core/` contains deterministic retrieval primitives implemented in
Rust: tokenization, BM25 scoring, and reciprocal-rank fusion. The Python layer
continues to own PDF extraction and pretrained-model inference. This boundary
keeps ML experimentation in Python while providing a low-level component for
future benchmarking and PyO3 integration. No speedup has been measured yet.

Run its tests from the project root:

```powershell
cargo test --manifest-path evidence_core/Cargo.toml
```

The current production pipeline remains Python-compatible. Rust is introduced
as a reproducible core first; the next integration step is exposing these
functions through a PyO3/maturin binding and comparing Python/Rust rankings for
exact agreement and latency.
