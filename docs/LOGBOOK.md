# VulnFormer AI — Engineering Logbook

## 2026-12-09 — Phase 0: Repository Initialization
- **Done:** Initialized repository at `C:\NLP\vulnformer-ai` on branch `main` (commit `1f328f0`) with `.gitignore` and initial `README.md`. Verified Conda `pytorch-gpu` (`Python 3.13.16`, `PyTorch 2.14.1+cu130`, `CUDA: True` on `NVIDIA GeForce RTX 3050 Laptop GPU`).
- **Next:** Finalize project scope and repository hygiene.

## 2026-12-13 — Plan Pivot & Workflow Update
- **Decided:** Updated `README.md` to pivot VulnFormer AI to an on-device C/C++ vulnerability triage tool (offline Python/PyTorch/LoRA/ONNX/INT8 pipeline -> Rust inference engine + LSP -> thin VS Code extension), cutting web-backend/Flutter/C++ core work and switching agent workflow to Full-Code Mode.
- **Next:** Lock in OS choice, clean up unused cut folders, and complete Phase 0 setup.

## 2026-12-15 — Development Environment Decision (Windows-Native)
- **Decided:** Keep everything **Windows-native** at `C:\NLP\vulnformer-ai` using **PowerShell** (do not use or suggest WSL2 unless a specific tool hits a verified blocker on Windows, in which case stop and document the exact failure and reason before switching).
- **Status:** Repo not yet published to GitHub. Verified that `backend/`, `frontend/`, `infrastructure/`, and `runtime/` contain 0 files (empty placeholder directories only) ready to be deleted by the user before publishing/committing.
- **Next:** Remove the four empty cut folders, finish Phase 0 files (`LICENSE`, `.gitattributes`, `.gitignore` update, pinned `requirements.txt`, `scripts/capture_env.py`), and publish the repository to GitHub.

## 2026-12-15 to 2026-12-16 — Phase 0: Environment Capture & Hygiene Completed
- **Done:**
  - Wrote `scripts/capture_env.py` and `ml/tests/test_capture_env.py`; re-verified CUDA (`PyTorch 2.14.1+cu130`, CUDA `13.0`, `NVIDIA GeForce RTX 3050 Laptop GPU` 4096 MiB, driver `621.40`, `AMD Ryzen 7 5800HS`, `15.41 GB` RAM, `Python 3.13.16`, commit `1f328f0`).
  - Installed `pytest==9.2.0` (`4 passed in 5.59s` in `pytorch-gpu`).
  - Added `LICENSE` (MIT), `.gitattributes`, `.editorconfig`, pinned `requirements.txt` and `requirements-dev.txt` (keeping CUDA `torch` install separate in `README.md`), and cleaned `.gitignore` (verified via `git check-ignore -v`).
  - Marked OpenVINO CPU benchmarking skipped in `README.md` because host CPU is AMD Ryzen 7 5800HS.
  - Reproduced full setup from scratch in a clean virtual environment (`4 passed in 2.35s` and `--require-cuda` passed).
- **Next:** Add `.github/` issue/PR templates, commit Phase 0 setup, publish to GitHub, create phase milestones, and start Phase 1 (dataset ingestion & leak-free splits).
