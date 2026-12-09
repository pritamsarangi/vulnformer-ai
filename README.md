# VulnFormer AI 🛡️⚡

End-to-end **C/C++ Security Vulnerability Detection & Multi-Runtime Transformer Inference Profiler**, built with PyTorch, LoRA, ONNX Runtime, Intel OpenVINO (INT8), C++, FastAPI, PostgreSQL (RLS), and Flutter Web.

## Core Engineering Objectives
1. **Model Progression & Justification:** Benchmark `BiLSTM` → `Custom Transformer Encoder (from scratch)` → `LoRA Fine-Tuned CodeBERT` on real-world C/C++ vulnerability datasets (**BigVul**, **CVEfixes**, and cross-project evaluation on **Devign** Linux Kernel/QEMU).
2. **Leak-Free Evaluation:** Project-level / commit-grouped splitting so models cannot memorize repository identifiers; evaluated using **F1**, **PR-AUC**, **Recall**, and **False Positive Rate**.
3. **Explainable Attention:** Surface token/line-level attention weights highlighting vulnerable code constructs (e.g., unsafe `malloc`/`memcpy`, bounds errors).
4. **Hardware-Aware Inference Engine:** Compare **PyTorch FP32** vs. **ONNX Runtime FP32** vs. **INT8 Quantized (OpenVINO / ONNX)** vs. **C++ Inference Engine** across latency (P50/P95/P99), throughput, memory footprint, and F1 delta.

## Repository Structure
- `ml/` — Data ingestion, project-level split scripts, notebooks, PyTorch experiments, ONNX/INT8 quantization pipelines, and ML tests
- `runtime/cpp/` — Native C++ inference & benchmarking engine (ONNX Runtime / OpenVINO C++ API)
- `backend/` — FastAPI inference gateway, multi-runtime router, caching, rate limiting, PostgreSQL RLS, and Prometheus telemetry
- `frontend/` — Flutter Web profiler & interactive vulnerability analyzer studio
- `infrastructure/` — Deployment configs and container definitions

## Setup Status
- [x] Phase 0: Repository initialized (`C:\NLP\vulnformer-ai`) & CUDA environment verified (`PyTorch 2.14.1+cu130` on `NVIDIA RTX 3050`)
- [ ] Phase 1: Dataset ingestion (`BigVul` / `Devign` / `CVEfixes`), leakage-free splitting & EDA
- [ ] Phase 2: `BiLSTM` vs. `Custom Transformer Encoder` vs. `LoRA CodeBERT` (FP16 on 4 GB VRAM)
- [ ] Phase 3: ONNX Export, INT8 Quantization (OpenVINO/ONNX) & C++ Runtime Benchmarking
- [ ] Phase 4: FastAPI Production Backend + WebSockets + Telemetry
- [ ] Phase 5: Flutter Web Studio + Attention Code Highlighter
- [ ] Phase 6 & 7: CI/CD Pipeline, Cloud Deploy (`$0` Tier) & Architecture Report
