# VulnFormer AI — Dataset Provenance, Verification & Policies

> All row counts, split sizes, commit checks, overlap measurements, and storage figures below were measured directly from files downloaded and processed on disk by `vulnformer.data.ingest` (`2026-12-22T07:03:22Z`), `vulnformer.data.overlap` (`2026-12-22T09:40:52Z`), and commit-metadata inspection on `2026-12-22`, never copied unverified from memory or model cards.

---

## 1. Storage & Reproducibility Environment

- **Raw storage:** `ml/data/raw/` (gitignored; total measured size **`881,587,863` bytes**, comprising `.hf_cache` `5.51 MB`, `devign` `21.26 MB`, `bigvul` `241.25 MB`, `primevul` `572.73 MB`). Local `HF_HUB_CACHE` / `HF_DATASETS_CACHE` isolation keeps `%USERPROFILE%\.cache\huggingface\datasets` unused (`False`).
- **Processed schema output:** `ml/data/processed/{devign,bigvul,primevul}.parquet` (gitignored; total measured size **`163,076,247` bytes**).
- **Machine-readable audit manifests (gitignored):**
  - `ml/data/processed/ingestion_manifest.json`
  - `ml/data/processed/cross_dataset_overlap.json`
- **Verified Python ingestion stack:** `Python 3.13.16`, `datasets==5.2.0`, `huggingface_hub==2.7.0`, `pyarrow==26.0.1`, `numpy==2.5.2`, `pandas==3.0.6`.
- **Regenerate raw + processed files from repo root:**
  ```powershell
  $env:PYTHONPATH = "ml/src"
  python -m vulnformer.data.ingest
  python -m vulnformer.data.overlap
  ```

---

## 2. Dataset Sources, Licenses & Row-Count Verification

### 2.1 PrimeVul
- **Official paper:** *"Vulnerability Detection with Code Language Models: How Far Are We?"* — https://arxiv.org/abs/2403.18624 (Ding et al.)
- **Official repository & direct data folder:** https://github.com/DLVulDet/PrimeVul (README links official Google Drive folder: https://drive.google.com/drive/folders/19iLaNDS0z99N8kB_jBRTmDLehwZBolMY)
- **Hugging Face source downloaded:** `starsofchance/PrimeVul` — https://huggingface.co/datasets/starsofchance/PrimeVul
- **Pinned revision SHA:** `a30276e1bbec449c1c932f6a664b4c06942154f1`
- **Selected files (excluding `_paired.jsonl` files):** `primevul_train.jsonl`, `primevul_valid.jsonl`, `primevul_test.jsonl`
- **Dates verified:** `2026-12-17` and `2026-12-22`
- **License & location:** **MIT License** (`LICENSE` file in https://github.com/DLVulDet/PrimeVul and HF repository metadata).
- **Construction & official split design:** Merges functions from **BigVul**, **CrossVul**, **CVEfixes**, and **DiverseVul** (excluding Devign), applying `PRIMEVUL-ONEFUNC` (single-function VFC filtering) and `PRIMEVUL-NVDCHECK` (NVD CVE description verification). Splits remove exact duplicates upfront and partition chronologically (**~80% / ~10% / ~10%** by commit timeline: oldest in `train`, middle in `validation`, newest in `test`), keeping all functions from the same commit together in one split (`0` shared hashes, `0` shared commits, and `0` shared `(project, commit)` groups between `validation` and `test`).
- **Loaded vs. official counts:**

| Metric | Loaded Count (Disk) | `train` | `validation` (`primevul_valid`) | `test` |
| --- | ---: | ---: | ---: | ---: |
| Total rows | **224,533** | 175,797 | 23,948 | 24,788 |
| Vulnerable (`label = 1`) | **6,004** (2.674%) | 4,862 | 593 | 549 |
| Safe (`label = 0`) | **218,529** | 170,935 | 23,355 | 24,239 |
| Empty code rows | **0** | 0 | 0 | 0 |
| Empty `commit` / `project` rows | **0 / 0** | 0 / 0 | 0 / 0 | 0 / 0 |
| Unique `commit` SHAs | **6,716** | 5,363 | 694 | 686 |
| Unique normalized hashes | **224,533** | 175,797 | 23,948 | 24,788 |
| Conflicting-label hashes (intra) | **0** | 0 | 0 | 0 |

- **Reconciliation note:** Loaded split counts (**175,797 / 23,948 / 24,788** = **224,533** total; **6,004** vulnerable; **218,529** safe across `754` projects and `6,716` commits) match **PrimeVul v0.1** exactly. The `starsofchance/PrimeVul` README summary and early preprint cite initial unrefined totals (~`235,768` / `6,968` vulnerable / `228,800` benign) prior to v0.1 metadata filtering.

---

### 2.2 BigVul
- **Official paper:** *"A C/C++ Code Vulnerability Dataset with Code Changes and CVE Summaries"* (Fan et al., MSR 2020)
- **Official repository:** https://github.com/ZeoVan/MSR_20_Code_vulnerability_CSV_Dataset
- **Hugging Face mirror downloaded:** `bstee615/bigvul` — https://huggingface.co/datasets/bstee615/bigvul
- **Pinned revision SHA:** `4d8647a9b52fdd2ae42343c60fd6c7c48bbff25e`
- **Files downloaded:**
  - `data/train-00000-of-00001-c6410a8bb202ca06.parquet`
  - `data/validation-00000-of-00001-d21ad392180d1f79.parquet`
  - `data/test-00000-of-00001-d20b0e7149fa6eeb.parquet`
- **Dates verified:** `2026-12-17` and `2026-12-22`
- **License & location:** **MIT License** (`LICENSE` file in https://github.com/ZeoVan/MSR_20_Code_vulnerability_CSV_Dataset; `bstee615/bigvul` HF card has no standalone `LICENSE` file—verify upstream repo and constituent OSS project licenses before any commercial distribution).
- **Code column & `func_before` vs. `func_after` audit:** Ingested `func_before` paired with label `vul`. Streaming check via `audit_bigvul_before_after()` (`2026-12-22`) verified on all `217,007` rows:
  - `vul = 0` (`206,112` rows): **`206,112` (`100%`) `identical_exact`** (`0` differing, `0` missing `func_after`).
  - `vul = 1` (`10,895` rows): `10,649` differ in code, `222` differ in whitespace only, `24` are `identical_exact`, `0` missing `func_after`.
- **Loaded vs. official counts:**

| Metric | Loaded Count (Disk) | `train` | `validation` | `test` |
| --- | ---: | ---: | ---: | ---: |
| Total rows | **217,007** | 150,908 | 33,049 | 33,050 |
| Vulnerable (`label = 1`) | **10,895** (5.0206%) | 8,714 | 1,155 | 1,026 |
| Safe (`label = 0`) | **206,112** | 142,194 | 31,894 | 32,024 |
| Empty code rows | **0** | 0 | 0 | 0 |
| Empty `commit` / `project` rows | **0 / 0** | 0 / 0 | 0 / 0 | 0 / 0 |
| Unique `commit` SHAs | **4,019** | 4,005 | 3,256 | 3,215 |
| Unique normalized hashes | **163,636** | 149,270 | 31,626 | 31,651 |

- **Reconciliation note:** Loaded vulnerable count (`10,895` across `309` projects and `4,019` commits) closely matches `MSR_data_cleaned.csv` (`~10,900` vulnerable out of `188,636` functions; MSR 2020 paper reported `~264,919` / `11,823` pre-cleaning). However, `bstee615/bigvul` contains **`53,371` intra-dataset duplicate rows (`24.5941%`)**, **`916` conflicting label hashes**, and heavy split overlap (`24,095` hashes shared between `train` and `test`), making its upstream split invalid for evaluation.

---

### 2.3 Devign (CodeXGLUE Defect-detection)
- **Official paper & upstream repo:** *"Devign: Effective Vulnerability Identification by Learning Comprehensive Program Semantics via Graph Neural Networks"* (Zhou et al., NeurIPS 2019), https://github.com/epicosy/devign
- **Official benchmark repo:** https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/Defect-detection
- **Hugging Face mirror downloaded:** `google/code_x_glue_cc_defect_detection` — https://huggingface.co/datasets/google/code_x_glue_cc_defect_detection
- **Pinned revision SHA:** `69bd48c03223c2104342acd9a807caf61ac3efb8`
- **Files downloaded:** `data/train-00000-of-00001.parquet`, `data/validation-00000-of-00001.parquet`, `data/test-00000-of-00001.parquet`
- **Dates verified:** `2026-12-17` and `2026-12-22`
- **License & location:** **Computational Use of Data Agreement (`C-UDA`)** for the dataset (specified in `microsoft/CodeXGLUE` `Code-Code/Defect-detection` and the `google/code_x_glue_cc_defect_detection` HF dataset card); CodeXGLUE repository scripts are under MIT (`LICENSE` in `microsoft/CodeXGLUE`).
- **Loaded vs. official counts:**

| Metric | Loaded Count (Disk) | `train` | `validation` | `test` |
| --- | ---: | ---: | ---: | ---: |
| Total rows | **27,318** | 21,854 | 2,732 | 2,732 |
| Vulnerable (`label = 1`) | **12,460** (45.611%) | 10,018 | 1,187 | 1,255 |
| Safe (`label = 0`) | **14,858** | 11,836 | 1,545 | 1,477 |
| Empty code rows | **0** | 0 | 0 | 0 |
| Empty `commit` / `project` rows | **0 / 0** | 0 / 0 | 0 / 0 | 0 / 0 |
| Unique `commit` SHAs | **12,316** | 10,533 | 2,025 | 2,068 |
| Unique normalized hashes | **27,239** | 21,796 | 2,732 | 2,730 |

- **Project composition inside Devign (external evaluation set):**
  - `FFmpeg`: `9,769` rows (`4,788` safe, `4,981` vulnerable; `9,717` unique hashes; `5,932` unique commits)
  - `qemu`: `17,549` rows (`10,070` safe, `7,479` vulnerable; `17,522` unique hashes; `6,384` unique commits)
  - Cross-project overlap inside Devign (`FFmpeg` vs `qemu`): **`0` shared hashes** and **`0` shared commits**.
- **Reconciliation note:** Loaded splits (`21,854` / `2,732` / `2,732`, `27,318` total across `2` projects and `12,316` commits) match `microsoft/CodeXGLUE` Defect-detection **100% exactly**. Overlap analysis found `79` intra-dataset duplicate rows (`0.2892%`), `76` conflicting label hashes, and small upstream split overlap (`train_vs_validation=8`, `train_vs_test=10`, `validation_vs_test=1`). Devign shares `2` commits / `(project, commit)` pairs with PrimeVul's official `validation`/`test` sets.

---

### 2.4 CVEfixes (Deferred)
- **Official repository:** https://github.com/secureIT-project/CVEfixes (Zenodo archive `~12.7 GB` `.zip`; HF mirrors up to `~59.1 GB`).
- **Status:** Intentionally **deferred** in Phase 1 until baseline training, ONNX export, and Rust inference work end-to-end on PrimeVul + BigVul + Devign.

---

## 3. Measured Overlap & Lower-Bound Contamination Audit (`2026-12-22`)

Normalization: `whitespace_collapse_sha256` (`" ".join(code.split())` -> SHA-256).

> **Lower-Bound Caveat:** Exact whitespace-normalized hashing and exact-hash purging detect identical or whitespace-reformatted functions only. They miss near-duplicates such as renamed variables, minor edits, and vulnerable/fixed siblings from the same commit (such as PrimeVul paired functions). Therefore, all counts below—and exact-hash purging itself—are a **strict lower bound on contamination**, which is why Task 2 also purges matching `commit` IDs and `(project, commit)` groups.

### 3.1 Within-Dataset Hygiene

| Dataset | Total Rows | Unique Hashes | Duplicate Rows | Label Conflicts | `train ∩ val` | `train ∩ test` | `val ∩ test` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `devign` | 27,318 | 27,239 | 79 (0.2892%) | 76 | 8 | 10 | 1 |
| `bigvul` | 217,007 | 163,636 | 53,371 (24.5941%) | 916 | 23,975 | 24,095 | 2,933 |
| `primevul` | 224,533 | 224,533 | 0 (0.0%) | 0 | 0 | 0 | 0 |

*Note: Within PrimeVul, `validation` and `test` also have **`0` shared commits** and **`0` shared `(project, commit)` groups**.*

### 3.2 Cross-Dataset Pairwise Overlap & Global Union

- **Combined rows across all 3 datasets:** `468,858`
- **Unique normalized hashes (union):** `335,217`
- **Shared across all 3 datasets:** `280` unique hashes

| Pair (`A vs B`) | Shared Unique Hashes | Rows in `A` matching `B` | Rows in `B` matching `A` | Agreed `0` | Agreed `1` | Disagreed (`0` vs `1`) | Intra-Dataset Ambiguous | Cross-Leakage Example (`train -> test`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `devign vs bigvul` | 330 | 332 (1.2153%) | 450 (0.2074%) | 134 | 19 | 168 | 9 | `devign[train] ∩ bigvul[test]=61`, `bigvul[train] ∩ devign[test]=42` |
| `devign vs primevul` | 458 | 460 (1.6839%) | 458 (0.2040%) | 198 | 34 | 224 | 2 | `devign[train] ∩ primevul[test]=13`, `primevul[train] ∩ devign[test]=59` |
| `bigvul vs primevul` | 79,683 | 106,883 (49.2532%) | 79,683 (35.4883%) | 77,233 | 1,814 | 215 | 421 | `bigvul[train] ∩ primevul[test]=798`, `primevul[train] ∩ bigvul[test]=15,708` |

---

## 4. Locked Cleaning & Splitting Policies (Decided `2026-12-22`, Pre-Experiment)

> **Pre-registration statement:** Both policies below were decided and recorded on **`2026-12-22` before any model training, tuning, or model evaluation results existed**. Exact-hash purging is a **lower bound** on contamination and is reinforced by commit-ID and `(project, commit)` purging.

### Policy 1 — Conflicting Labels
1. **Within each training pool:** Drop every row whose normalized-code hash appears with both `0` and `1` labels inside that dataset (e.g., all `2,307` rows across BigVul's `916` conflicting hashes).
2. **Across datasets (no PrimeVul precedence):** Also drop from all training pools any normalized hash that has disagreeing labels across datasets (any hash whose observed label set across datasets contains both `0` and `1`).
3. **Evaluation immutability & reporting:** Do **not** modify PrimeVul's official `validation` (`23,948`) or `test` (`24,788`) rows—only report their internal conflict counts (`0` in `validation`, `0` in `test`; similarly report Devign's `76` internal conflict hashes when used as an external test set).
4. **Mandatory accounting:** Count and log exact unique hashes and rows removed per dataset/rule (`splits.py` output manifest). Measured `2026-12-22` preview impact against both training pools is small: `794 / 175,797` conflict rows in `primevul[train]`, `2,785 / 217,007` conflict rows in `bigvul_all`.

### Policy 2 — Evaluation Isolation & Leak-Free Splits
1. **Primary benchmark & external test role:**
   - **PrimeVul `validation` (`23,948`) and `test` (`24,788`)** form the untouched primary benchmark.
   - **Devign (`27,318`)** is strictly an **external test set only**, never used as a training source for primary models.
2. **Training-pool purge rules (hash + commit + `(project, commit)`):**
   - Because all three datasets have `100%` populated 40-char `commit` SHAs (`0` empty commits/projects), purge from every training pool (`primevul[train]`, `bigvul`) **any row** whose:
     - normalized-code hash matches *any* row in `primevul[validation]`, `primevul[test]`, or `devign`, **OR**
     - `commit` ID or `(project, commit)` group matches *any* row in `primevul[validation]`, `primevul[test]`, or `devign`.
   - Measured `2026-12-22` total union removal preview (conflicts + eval hash + eval commit):
     - `primevul[train]`: **`3,573 / 175,797` rows (`2.0325%`)** removed -> **`172,224` (`97.9675%`)** remaining.
     - `bigvul_all` (before intra-BigVul dedup): **`9,342 / 217,007` rows (`4.3049%`)** removed -> **`207,665` (`95.6951%`)** remaining before intra-dataset deduplication.
3. **Validation vs. test cross-check & immutable manifest:**
   - Task 2 explicitly checks and logs overlap between `validation` and `test` themselves (`primevul[validation]` vs `primevul[test]` = `0` hashes, `0` commits, `0` `(project, commit)`; `primevul[val/test]` vs `devign` = `2` shared commits + `458` total Devign–PrimeVul hashes).
   - Task 2 persists the exact validation/test normalized-code hash manifests with a cryptographic checksum and adds an automated test that fails if those manifests ever change.

---

## 5. Secondary Experiment Plan: Cross-Project Generalization (`FFmpeg` ↔ `qemu` on Devign)

> **Clearly Labelled Secondary Experiment (Separate from Primary Benchmark):** This experiment evaluates zero-shot cross-repository generalization between Devign's two projects only (`FFmpeg` and `qemu`). Results must **never** be merged with or used to tune hyperparameters for the primary PrimeVul + Devign-external benchmark.

- **Verified Data Structure (`2026-12-22`):**
  - `FFmpeg`: `9,769` rows (`4,788` safe, `4,981` vuln), `9,717` unique hashes, `5,932` unique commits.
  - `qemu`: `17,549` rows (`10,070` safe, `7,479` vuln), `17,522` unique hashes, `6,384` unique commits.
  - Overlap between `FFmpeg` and `qemu`: **`0` shared normalized hashes**, **`0` shared commits**.
- **Two Bidirectional Runs:**
  1. **`FFmpeg -> qemu`:** Deduplicate & drop intra-project conflicting-label hashes inside `FFmpeg`; split `FFmpeg` by `commit` group into train/validation (~85%/15%); evaluate zero-shot on cleaned `qemu` (and report raw vs. dedup `qemu`).
  2. **`qemu -> FFmpeg`:** Symmetric setup training/validating on commit-grouped deduplicated `qemu` and testing on cleaned `FFmpeg`.
- **Mandatory Limitation Note (2 Groups Only):** Devign contains **only `N = 2` project groups** (`FFmpeg` and `qemu`) with an artificially balanced positive rate (`~45.6%` overall vs. `2.67%` in PrimeVul). Cross-project performance between two repositories measures distribution sensitivity across those two codebases rather than general cross-project generalization across C/C++ ecosystems.
