# VulnFormer AI — Engineering Logbook

## 2026-12-09 — Phase 0: Repository Initialization
- **Done:** Initialized repository at `C:\NLP\vulnformer-ai` on branch `main` (commit `1f328f0`) with `.gitignore` and initial `README.md`. Verified Conda `pytorch-gpu` (`Python 3.13.16`, `PyTorch 2.14.1+cu130`, `CUDA: True` on `NVIDIA GeForce RTX 3050 Laptop GPU`).
- **Next:** Finalize project scope and repository hygiene.
- **My notes:** Starting the repo by confirming CUDA works on my RTX 3050 (4 GB VRAM) right away avoids hitting driver or environment surprises later when training starts.

## 2026-12-13 — Plan Pivot & Workflow Update
- **Decided:** Updated `README.md` to pivot VulnFormer AI to an on-device C/C++ vulnerability triage tool (offline Python/PyTorch/LoRA/ONNX/INT8 pipeline -> Rust inference engine + LSP -> thin VS Code extension), cutting web-backend/Flutter/C++ core work and switching agent workflow to Full-Code Mode.
- **Next:** Lock in OS choice, clean up unused cut folders, and complete Phase 0 setup.
- **My notes:** Cutting the web/mobile parts and focusing on one offline ML -> ONNX -> Rust -> VS Code pipeline keeps the project realistic on a single laptop while giving me a real local developer tool.

## 2026-12-15 — Development Environment Decision (Windows-Native)
- **Decided:** Keep everything **Windows-native** at `C:\NLP\vulnformer-ai` using **PowerShell** (do not use or suggest WSL2 unless a specific tool hits a verified blocker on Windows, in which case stop and document the exact failure and reason before switching).
- **Status:** Repo not yet published to GitHub. Verified that `backend/`, `frontend/`, `infrastructure/`, and `runtime/` contain 0 files (empty placeholder directories only) ready to be deleted by the user before publishing/committing.
- **Next:** Remove the four empty cut folders, finish Phase 0 files (`LICENSE`, `.gitattributes`, `.gitignore` update, pinned `requirements.txt`, `scripts/capture_env.py`), and publish the repository to GitHub.
- **My notes:** Staying Windows-native in PowerShell avoids dual-environment setup overhead, and I will only switch to WSL2 if a specific ML or Rust build tool hits an actual blocker on Windows.

## 2026-12-15 to 2026-12-16 — Phase 0: Environment Capture & Hygiene Completed
- **Done:**
  - Wrote `scripts/capture_env.py` and `ml/tests/test_capture_env.py`; re-verified CUDA (`PyTorch 2.14.1+cu130`, CUDA `13.0`, `NVIDIA GeForce RTX 3050 Laptop GPU` 4096 MiB, driver `621.40`, `AMD Ryzen 7 5800HS`, `15.41 GB` RAM, `Python 3.13.16`, commit `1f328f0`).
  - Installed `pytest==9.2.0` (`4 passed in 5.59s` in `pytorch-gpu`).
  - Added `LICENSE` (MIT), `.gitattributes`, `.editorconfig`, pinned `requirements.txt` and `requirements-dev.txt` (keeping CUDA `torch` install separate in `README.md`), and cleaned `.gitignore` (verified via `git check-ignore -v`).
  - Marked OpenVINO CPU benchmarking skipped in `README.md` because host CPU is AMD Ryzen 7 5800HS.
  - Reproduced full setup from scratch in a clean virtual environment (`4 passed in 2.35s` and `--require-cuda` passed).
- **Next:** Add `.github/` issue/PR templates, commit Phase 0 setup, publish to GitHub, create per-phase milestones, and start Phase 1.
- **My notes:** Re-installing everything in a fresh venv proved our pinned requirements actually work cleanly without hidden dependencies, and `capture_env.py` lets every future run log exact hardware and package versions automatically.

## 2026-12-17 to 2026-12-22 — Phase 1 (Task 1): Dataset Ingestion, Overlap Audit & Policy Lock
- **Done:**
  - Committed and published Phase 0 setup to GitHub (`origin/main`), created six per-phase milestones (**Phase 1** through **Phase 6**), and branched `feat/phase1-data-ingestion` linked to Issue `#1`.
  - Pinned `datasets==5.2.0`, `huggingface_hub==2.7.0`, and `pyarrow==26.0.1` alongside Python `3.13.16`, `numpy==2.5.2`, and `pandas==3.0.6`.
  - Built and tested `hf_utils.py`, `ingest.py`, and `overlap.py` (`17/17` tests passing); ingested **Devign** (`27,318`), **BigVul** (`217,007`), and **PrimeVul** (`224,533`) into gitignored `ml/data/raw/` and `ml/data/processed/`.
- **Caught & Fixed:**
  - Renamed `ml/tests/text_overlap.py` -> `ml/tests/test_overlap.py` so `pytest` discovered the 5 overlap tests, added the fail-loud `SPLITS` guard to `overlap.py`, and fixed missing trailing newline in `requirements.txt`.
- **Decided (2026-12-22, Pre-Experiment):**
  - Deferred **CVEfixes**; locked Policy 1 (drop intra/cross label conflicts across training pools, no PrimeVul precedence, keep PrimeVul val/test untouched) and Policy 2 (PrimeVul val/test untouched, Devign external test only + separate `FFmpeg` ↔ `qemu` secondary experiment, purge eval hashes + commits + `(project, commit)`).
- **Next:** Harden repo hygiene (`chore/repo-hygiene`) and data pipeline (`feat/phase1-data-hardening`) before Task 2 splits.
- **My notes:** Seeing 79,683 shared hashes between BigVul and PrimeVul and 24,095 train/test duplicates inside BigVul proved why auditing overlap comes before training; writing our cleaning rules down before seeing any model score keeps evaluation honest.

## 2026-12-27 — Phase 1 Hardening: Repo Hygiene, Commit Normalization & Clean Pipeline
- **Done:**
  - **Branch 1 (`chore/repo-hygiene`, merged to `main`):** Tightened `.gitignore` (`ml/data/*`, global `.parquet`/`.jsonl`/`.arrow`/`.npy`/`.npz`/`.ckpt`, `/.vscode/` keeping `extension/.vscode/launch.json`), enforced `* text=auto eol=lf` (`*.ps1 text eol=crlf`) in `.gitattributes`, dropped unused `psutil` & `requests` from `requirements.txt`, hardened `capture_env.py` (`"broken"` torch handling, 40-char SHA, `git_dirty`, updated packages, `packed-refs`/detached `HEAD` tests; `20 passed`).
  - **Branch 2 (`feat/phase1-data-hardening`):** Added `pyproject.toml` (editable install + `pytest pythonpath`, removing `sys.path` hacks), extracted shared `common.py` (`normalize_code`, `hash_normalized_code`, `SPLITS`), built `commits.py` and `clean.py`, hardened `ingest.py` (`--skip-download` preserves SHAs, fail on empty `project`/`commit` or ambiguous splits, byte-for-byte code test), and added `test_clean.py` + real-data `test_data_contract.py` (`26 passed in 10.24s`).
  - Saved path-free `requirements.lock.txt` (`pip freeze --exclude-editable`).
- **Corrected & Computed Findings:**
  - Replaced our earlier "100% 40-char SHA" claim with measured audit counts: **Devign** `100.0%` (`27,318`), **BigVul** `98.9023%` (`2,382` messy rows: `1,584` `#`/`?` stripped, `219` prefix-matched, `316` unresolved prefixes, `263` tag-style), **PrimeVul** `99.882%` (`265` messy rows: `5` prefix-matched, `204` unresolved prefixes, `56` tag-style such as `curl-7_50_2~32`).
  - Confirmed `date` column has `0` non-empty rows across all three datasets (relying on PrimeVul's chronological split), and confirmed `primevul[train]` shares `13` raw (`14` normalized) commits with `validation` and `14` with `test` before purging.
  - Flagged `246` `vul=1` rows (`24` exact + `222` whitespace-only) in BigVul whose normalized `func_before` equals `func_after`.
  - Cleaning outputs (`ml/data/clean/`): `primevul_train_clean` kept `172,223` (`3,574` removed = `2.033%`; `167,504` excluding `1,461` `FFmpeg` + `3,258` `qemu`); `bigvul_clean` kept `157,420` (`59,587` removed across conflicts, eval purge, and `50,173` duplicates; `154,942` excluding `1,191` `FFmpeg` + `1,287` `qemu`). Because `FFmpeg` and `qemu` appear in both training corpora, Devign gets two eval variants (standard, and with `FFmpeg`/`qemu` removed from training). Post-clean verification passed with `0` leaked hashes/commits and `0` label conflicts.
- **Next:** Task 2 — leak-free project/commit-grouped splits (`splits.py`), saved validation/test hash manifests with checksums + immutability test, and EDA (`PR-AUC` + label rates by length bucket).
- **My notes:** Normalizing messy commit IDs (`#`/`?` fragments and 7-char prefixes) caught a 14th shared commit between PrimeVul train and validation that raw matching missed, and finding FFmpeg and qemu in both training sets showed why Devign has to be reported both with and without those projects removed from training.

## 2026-12-28 — Phase 1 (Task 2): Frozen Eval Manifests & Project-Commit-Grouped Splits
- **Done:**
  - Merged `docs/fix-datasets-sources` -> `main` (replaced unverified PrimeVul v0.1 claim with checked reconciliation note, cited Devign NeurIPS 2019 + CodeXGLUE + `C-UDA`, removed third-party `epicosy/devign`, and documented Option A eval rule + CodeXGLUE `test` reference), then branched `feat/phase1-splits`.
  - Built and verified `ml/src/vulnformer/data/splits.py`, `ml/tests/test_splits.py`, and expanded `ml/tests/test_data_contract.py`; generated strictly LF manifests (`eval_manifest.json`, `splits_manifest.json`, `secondary_devign_splits.json`, zero timestamps) and ignored `.tsv` lists under `ml/data/splits/`.
  - **Frozen eval sets (`eval_manifest.json`, freeze-once unless `--refreeze`):** `primevul_validation` (`23,948` / `593` pos), `primevul_test` (`24,788` / `549` pos), `devign_purge` (`27,318` raw rows purged from training), and `devign_scoring` (`27,163` / `12,381` pos conflict-free clean rows scored).
  - **Primary tracks (`seed = 42`, `sha256_seed_project_commit`):** Track A `primevul` (`172,223`, `2.5902%` pos), Track B `combined` (`255,171`, `4.1776%` pos; `74,472` cross-pool BigVul dupes dropped vs. PrimeVul, `82,948` net new), Track C (`167,504` PrimeVul / `249,992` combined without `FFmpeg`/`qemu`), and Track D `dev_small` (`17,666` across `504` groups, never for reported results).
  - **Secondary Devign 85/15 splits:** `FFmpeg` (`8,216` train / `1,450` val -> `17,497` `qemu` test) and `qemu` (`14,860` train / `2,637` val -> `9,666` `FFmpeg` test).
  - Added freeze-once drift abort + `--refreeze` stderr warning, `CommitNormalizer` re-normalization inside `verify_eval_manifest_and_track_isolation`, strict `\n` parsing in `_read_track_rows`, 6 cross-track subset/BigVul-only/hash-dedup invariants, `assertRaisesRegex` checks across all tamper cases (fixing Case 3 and Case 6), and pinned literal counts + `hash_list_sha256` digests in `EvalAndSplitContractTests`. Verified **`pytest ml/tests -v` -> `32 passed in 32.50s`**, `0` leaks across all 5 tracks, and `CRLF=0`.
- **Caught & Fixed:**
  - Corrected synthetic `devign_purge` `unique_hash_count` expectation (`6` unique hashes vs. `7` `(hash, label)` pairs) and replaced Windows `write_text` CRLF output on JSON manifests with `_write_json_lf`.
  - Caught Case 3 (duplicate ID) and Case 6 (commit leak) previously failing on un-updated `splits_manifest.json` row counts before reaching their intended checks, and fixed a `NameError` at the end of the new relationship test.
- **Next:** Complete Task 2 Understanding Check, squash-and-merge `feat/phase1-splits` -> `main`, then start Task 3 (EDA with `PR-AUC` & length buckets + rule/TF-IDF baselines).
- **My notes:** Freezing `eval_manifest.json` once, splitting commit groups by `SHA-256(seed:project\tcommit)`, and asserting exact error messages with `assertRaisesRegex` keeps eval numbers tamper-evident and ensures leak checks fail for the right reason.

## 2026-12-28 — Phase 1 (Task 3): Evaluation Metrics & Training/Val EDA
- **Done:**
  - Built `ml/src/vulnformer/eval/metrics.py` (`average_precision`, fractional tie-handled top-fraction precision/recall, `(project, commit) proxy` `recall_at_k_per_group` for groups with `size > k` and `>= 1` positive, `recall_at_fpr` 1%/5%, `fpr_at_recall` 90%, and single-operating-point binary metrics) + `ml/tests/test_metrics.py`.
  - Built `ml/src/vulnformer/data/eda.py` + `ml/tests/test_eda.py` restricted strictly to Track A, Track B, and `primevul_validation` (never touching `primevul_test` or `devign`), generating timestamp-free `results/eda_summary.json` and a seeded 40-sample spot-check file in gitignored `results/raw/spot_check_train_40.md`.
  - Verified `git check-ignore -v` on `results/raw/spot_check_train_40.md` and ran `pytest ml/tests -v` (`39 passed`).
- **Key Findings:**
  - Strong length confounder across every split: positive rate jumps >41x across Track A token-length quintiles (`0.2014%` in `Q1: 1-39` -> `8.3387%` in `Q5: 318+`), and `11.6761%` of Track A (`11.8131%` of `primevul_validation`) functions exceed `512` regex tokens.
  - `72.5622%` of Track A positives (`73.5245%` in `primevul_validation`) have a near-identical safe sibling (`>= 80%` token similarity) in the same commit; `86.0263%` of Track A rows (`84.2409%` of validation, including `19,581` safe functions) carry `cwe_ids`, confirming `cwe_ids` must never be used as an input feature.
  - Spot check confirmed noisy commit-level BigVul positives (e.g., an empty constructor and a mock helper) alongside real kernel vulnerability fixes in PrimeVul.
- **Next:** Task 4 — regex single-operating-point baseline + TF-IDF & Logistic Regression baseline (`feat/phase1-baselines`).
-- **My notes:** Spot-checking `results/raw/spot_check_train_40.md` made BigVul's commit-level label noise obvious right away (an empty constructor and a test mock marked vulnerable vs. real security-critical functions like `nfsd_setuser` and `png_set_text_2`), and the EDA numbers showed key traps for Task 4: long functions (`Q5`) are >41x more likely to be positive in Track A than `Q1`, `73.52%` of `primevul_validation` positives have a near-identical safe sibling in the same commit, and `cwe_ids` appear on 84% of validation rows including safe ones so CWE metadata can never be used as a model feature.