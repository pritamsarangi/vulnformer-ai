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


## 2026-12-17 to 2026-12-22 — Phase 1 (Task 1): Dataset Ingestion, Overlap Audit & Policy Lock
- **Done:**
  - Committed and published Phase 0 setup to GitHub (`origin/main`), created Milestone `Phases 1–6`, and branched `feat/phase1-data-ingestion`.
  - Verified compatibility and pinned `datasets==5.2.0`, `huggingface_hub==2.7.0`, and `pyarrow==26.0.1` in `requirements.txt` alongside Python `3.13.16`, `numpy==2.5.2`, and `pandas==3.0.6`.
  - Built and tested `ml/src/vulnformer/data/hf_utils.py`, `ingest.py`, and `overlap.py` (`17/17` tests passing via `pytest ml/tests -v`).
  - Downloaded and normalized **Devign** (`27,318`), **BigVul** (`217,007`), and **PrimeVul v0.1** (`224,533`) strictly inside gitignored `ml/data/raw/` (`881,587,863` bytes; `%USERPROFILE%\.cache\huggingface\datasets` unused) and `ml/data/processed/` (`163,076,247` bytes). Recorded verified URLs, SHAs, licenses, and counts in `docs/DATASETS.md`.
- **Caught & Fixed:**
  - Fixed a typo where `ml/tests/text_overlap.py` prevented `pytest` from discovering the 5 overlap tests (renamed to `ml/tests/test_overlap.py`), added the fail-loud `SPLITS` guard to `overlap.py`, and added the trailing newline to `requirements.txt`.
- **Measured Findings:**
  - Raw BigVul `vul=0` (`206,112` rows) has `100%` byte-for-byte identical `func_before` and `func_after`, while upstream `bstee615/bigvul` contains `53,371` duplicate rows (`24.5941%`), `916` label-conflict hashes, and `24,095` hashes shared between `train` and `test`.
  - PrimeVul `validation` (`23,948`) and `test` (`24,788`) match v0.1 counts with `0` duplicates, `0` conflicts, and `0` hash/commit overlap against each other, while `bigvul` and `primevul` share `79,683` normalized hashes (`798` `bigvul[train] -> primevul[test]`).
  - All three datasets have `0` empty `commit` or `project` entries (`100%` 40-char Git SHAs). Devign's `FFmpeg` (`9,769`) and `qemu` (`17,549`) share `0` hashes and `0` commits.
- **Decided (2026-12-22, Pre-Experiment):**
  - **CVEfixes:** Deferred until the end-to-end pipeline runs cleanly on PrimeVul + BigVul + Devign.
  - **Policy 1 (Conflicting Labels):** Drop intra-dataset and cross-dataset conflicting-label hashes across all training pools (no PrimeVul precedence); leave PrimeVul `validation`/`test` unmodified.
  - **Policy 2 (Evaluation Isolation):** Keep PrimeVul `validation`/`test` untouched as primary benchmark; use Devign as an external test set only (plus a separate 2-group `FFmpeg` ↔ `qemu` secondary experiment); purge from all training pools any row matching an eval normalized hash (`lower bound`), `commit` ID, or `(project, commit)` group (`2.0325%` of `primevul[train]`, `4.3049%` of `bigvul_all`).
- **Next:** Task 2 — implement `splits.py` (clean splits, exact removal counts, checksummed eval hash manifest + immutability test) and exploratory data analysis.
