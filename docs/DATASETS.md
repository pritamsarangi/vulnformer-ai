# VulnFormer AI — Dataset Provenance, Verification & Policies

> Every row count, split size, commit-normalization count, date check, overlap metric, and cleaning total below was computed directly from files on disk by `vulnformer.data.ingest` (`2026-12-27T14:33:31Z`), `vulnformer.data.overlap` (`2026-12-27T14:33:44Z`), and `vulnformer.data.clean` (`2026-12-27T14:34:20Z`).

---

## 1. Storage & Reproducibility Environment

- **Raw storage:** `ml/data/raw/` (gitignored; **`881,587,989` bytes** total including `.revision_sha` sidecars). Local `HF_HUB_CACHE` / `HF_DATASETS_CACHE` isolation keeps `%USERPROFILE%\.cache\huggingface\datasets` unused.
- **Lossless processed schema:** `ml/data/processed/{devign,bigvul,primevul}.parquet` (gitignored; **`163,087,839` bytes** total alongside `ingestion_manifest.json` and `cross_dataset_overlap.json`). `ingest.py` preserves `function_code` byte-for-byte, raises on empty `project`/`commit` or ambiguous split files, and preserves pinned revision SHAs on `--skip-download`.
- **Cleaned outputs (`ml/data/clean/`):** Parquet outputs (`primevul_train_clean.parquet`, `bigvul_clean.parquet`, `primevul_validation.parquet`, `primevul_test.parquet`, `devign_eval.parquet`) are gitignored; the lightweight **`cleaning_manifest.json`** (`5,872` bytes) logs exact per-rule removal counts.
- **Verified Python data stack:** `Python 3.13.16`, `datasets==5.2.0`, `huggingface_hub==2.7.0`, `pyarrow==26.0.1`, `numpy==2.5.2`, `pandas==3.0.6`.
- **Regenerate all outputs from repo root (after `pip install -e . --no-build-isolation --no-deps`):**
  ```powershell
  python -m vulnformer.data.ingest --skip-download
  python -m vulnformer.data.overlap
  python -m vulnformer.data.clean
  ```

---

## 2. Dataset Sources, Licenses & Computed Verification

### 2.1 PrimeVul
- **Official paper:** *"Vulnerability Detection with Code Language Models: How Far Are We?"* — https://arxiv.org/abs/2403.18624 (Ding et al.)
- **Official repository & direct data folder:** https://github.com/DLVulDet/PrimeVul (README links official Google Drive folder: https://drive.google.com/drive/folders/19iLaNDS0z99N8kB_jBRTmDLehwZBolMY)
- **Hugging Face source downloaded:** `starsofchance/PrimeVul` — https://huggingface.co/datasets/starsofchance/PrimeVul
- **Pinned revision SHA:** `a30276e1bbec449c1c932f6a664b4c06942154f1`
- **Selected files (excluding `_paired.jsonl` files):** `primevul_train.jsonl`, `primevul_valid.jsonl`, `primevul_test.jsonl`
- **Dates verified:** `2026-12-17` and `2026-12-27`
- **License & location:** **MIT License** (`LICENSE` file in https://github.com/DLVulDet/PrimeVul and HF repository metadata).
- **Construction & official split design:** Merges functions from **BigVul**, **CrossVul**, **CVEfixes**, and **DiverseVul** (excluding Devign), applying `PRIMEVUL-ONEFUNC` and `PRIMEVUL-NVDCHECK`. Because the ingested `date` column has **`0` non-empty rows** across all three datasets, this project relies directly on PrimeVul's official chronological split (~80% / ~10% / ~10% by commit timeline). Note that `primevul[train]` shares **`13` raw commits (`14` after normalization) with `validation`** and **`14` commits with `test`** — our cleaning purge removes all of them from `primevul_train_clean.parquet`, while `validation` and `test` themselves share `0` hashes and `0` commits.
- **Loaded & commit-audit counts:**

| Metric | Total Loaded | `train` | `validation` (`primevul_valid`) | `test` |
| --- | ---: | ---: | ---: | ---: |
| Total rows | **224,533** | 175,797 | 23,948 | 24,788 |
| Vulnerable (`label = 1`) | **6,004** (2.674%) | 4,862 | 593 | 549 |
| Safe (`label = 0`) | **218,529** | 170,935 | 23,355 | 24,239 |
| Empty code / `project` / `commit` | **0 / 0 / 0** | 0 | 0 | 0 |
| Non-empty `date` rows | **0** | — | — | — |
| Raw 40-char hex SHAs | **224,268 (99.882%)** | — | — | — |
| Messy `commit` rows | **265** | — | — | — |
| Unique normalized commits | **6,711** (6,716 raw) | 5,363 raw | 694 raw | 686 raw |
| Unique normalized code hashes | **224,533** | 175,797 | 23,948 | 24,788 |
| Conflicting-label hashes (intra) | **0** | 0 | 0 | 0 |

- **Messy commit breakdown (`265` rows):** `5` resolved via `>=7`-char project-scoped prefix match, `204` unresolved `>=7`-char hex abbreviations, `56` unresolvable tag-style IDs (e.g., `curl-7_50_2~32`), `0` `<7`-char hex IDs.
- **Reconciliation note:** Loaded counts (224,533 total; 6,004 vulnerable across 754 projects) are lower than the counts cited in the PrimeVul paper (about 235,768 total and 6,968 vulnerable). The cause of this gap has not been independently verified. Before citing a reason, check the PrimeVul repository README and release notes.

---

### 2.2 BigVul
- **Official paper:** *"A C/C++ Code Vulnerability Dataset with Code Changes and CVE Summaries"* (Fan et al., MSR 2020)
- **Official repository:** https://github.com/ZeoVan/MSR_20_Code_vulnerability_CSV_Dataset
- **Hugging Face mirror downloaded:** `bstee615/bigvul` — https://huggingface.co/datasets/bstee615/bigvul
- **Pinned revision SHA:** `4d8647a9b52fdd2ae42343c60fd6c7c48bbff25e`
- **Files downloaded:** `train-00000-of-00001-c6410a8bb202ca06.parquet`, `validation-00000-of-00001-d21ad392180d1f79.parquet`, `test-00000-of-00001-d20b0e7149fa6eeb.parquet`
- **Dates verified:** `2026-12-17` and `2026-12-27`
- **License & location:** **MIT License** (`LICENSE` file in https://github.com/ZeoVan/MSR_20_Code_vulnerability_CSV_Dataset; verify constituent OSS project licenses for commercial use).
- **`func_before` vs. `func_after` label-noise audit:**
  - `vul = 0` (`206,112` rows): **`206,112` (`100%`) `identical_exact`**.
  - `vul = 1` (`10,895` rows): `10,649` differ in code, while **`246` rows (`24` `identical_exact` + `222` `differ_whitespace_only`) have `func_before` identical to `func_after` after normalization** — confirmed label/commit extraction noise to keep in mind during error analysis.
- **Loaded & commit-audit counts:**

| Metric | Total Loaded | `train` | `validation` | `test` |
| --- | ---: | ---: | ---: | ---: |
| Total rows | **217,007** | 150,908 | 33,049 | 33,050 |
| Vulnerable (`label = 1`) | **10,895** (5.0206%) | 8,714 | 1,155 | 1,026 |
| Safe (`label = 0`) | **206,112** | 142,194 | 31,894 | 32,024 |
| Empty code / `project` / `commit` | **0 / 0 / 0** | 0 | 0 | 0 |
| Non-empty `date` rows | **0** | — | — | — |
| Raw 40-char hex SHAs | **214,625 (98.9023%)** | — | — | — |
| Messy `commit` rows | **2,382** | — | — | — |
| Unique normalized commits | **4,019** (4,019 raw) | 4,005 raw | 3,256 raw | 3,215 raw |
| Unique normalized code hashes | **163,636** | 149,270 | 31,626 | 31,651 |

- **Messy commit breakdown (`2,382` rows):** `1,584` stripped `#diff-...`/`?w=1` fragments to 40-char SHAs, `219` prefix-matched `>=7`-char hex abbreviations within project, `316` unresolved `>=7`-char hex abbreviations, `263` unresolvable non-hex/tag-style IDs, `0` `<7`-char hex IDs.
- **Reconciliation note:** Positive count (`10,895` across `309` projects) aligns with `MSR_data_cleaned.csv` (`~10,900` / `188,636`), but upstream `bstee615/bigvul` contains **`53,371` duplicates (`24.5941%`)**, **`916` intra-dataset conflict hashes**, and **`24,095` shared `train`/`test` hashes**, making its upstream split unusable as-is.

---

### 2.3 Devign (CodeXGLUE Defect-detection)
- **Official paper & benchmark:** Zhou et al., NeurIPS 2019, *"Devign: Effective Vulnerability Identification by Learning Comprehensive Program Semantics via Graph Neural Networks"* (https://arxiv.org/abs/1909.03496); CodeXGLUE Defect-detection page (https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/Defect-detection)
- **Hugging Face mirror downloaded:** `google/code_x_glue_cc_defect_detection` (https://huggingface.co/datasets/google/code_x_glue_cc_defect_detection, `revision_sha`: `69bd48c03223c2104342acd9a807caf61ac3efb8`)
- **Dates verified:** `2026-12-17` and `2026-12-27`
- **License & location:** **Computational Use of Data Agreement (`C-UDA`)** — see https://github.com/microsoft/CodeXGLUE and https://huggingface.co/datasets/google/code_x_glue_cc_defect_detection (repository scripts in `microsoft/CodeXGLUE` are under MIT).
- **Loaded & commit-audit counts (`0` empty `date`, `code`, `project`, `commit`; `100.0%` 40-char SHAs across `12,316` unique commits):**

| Metric | Total Loaded | `train` | `validation` | `test` |
| --- | ---: | ---: | ---: | ---: |
| Total rows | **27,318** | 21,854 | 2,732 | 2,732 |
| Vulnerable (`label = 1`) | **12,460** (45.611%) | 10,018 | 1,187 | 1,255 |
| Safe (`label = 0`) | **14,858** | 11,836 | 1,545 | 1,477 |
| Raw 40-char hex SHAs | **27,318 (100.0%)** | — | — | — |
| Unique normalized code hashes | **27,239** | 21,796 | 2,732 | 2,730 |

- **Project composition & why Devign is NOT strictly project-external:**
  - `FFmpeg` (`9,769` rows: `4,788` safe, `4,981` vuln, `9,717` unique hashes, `5,932` commits) and `qemu` (`17,549` rows: `10,070` safe, `7,479` vuln, `17,522` unique hashes, `6,384` commits); **`0` shared hashes and `0` shared commits** between `FFmpeg` and `qemu`.
  - **Shared projects across training corpora:** Both `FFmpeg` and `qemu` appear heavily in BigVul (`2,302` `FFmpeg`, `3,664` `qemu` across raw splits; `1,191` `FFmpeg` and `1,287` `qemu` remaining in `bigvul_clean.parquet`) and PrimeVul (`2,221` `FFmpeg` + `5,078` `qemu`/`qemu-kvm` in raw `train`; `1,461` `FFmpeg` and `3,258` `qemu` remaining in `primevul_train_clean.parquet`). Therefore Devign MUST be reported in **two evaluation variants**:
    1. **Standard Devign cross-dataset eval:** Evaluated after training on cleaned training pools (hash- and commit-purged against Devign, preserving other functions from `FFmpeg`/`qemu`).
    2. **Strict project-external Devign eval:** Evaluated after excluding all `FFmpeg` and `qemu` rows from training (`167,504` rows in `primevul_train_clean`, `154,942` rows in `bigvul_clean`).
- **Evaluation rule (Option A — Purge Raw, Score Clean) & CodeXGLUE `test` reference:**
  - **Training purge set (`devign_purge`):** All **`27,318` raw rows** (`27,239` unique normalized hashes, `12,316` normalized commits) are purged from every training pool.
  - **External scoring set (`devign_scoring`):** Drops Devign's `76` conflicting-label hashes (`152` rows) and removes `3` remaining same-label duplicate rows (keeping the row with the lexicographically smallest `id`), leaving **`27,163` clean rows** (`14,782` safe, `12,381` vulnerable; `45.5804%` positive; `12,252` unique commits).
  - **CodeXGLUE `test` split (reference only, not a separate evaluation variant):** `2,732` raw rows (`1,477` safe, `1,255` vulnerable; `45.937%` positive; `2,730` unique hashes; `2,068` commits); dropping its `2` conflicting-label hashes (`4` rows) gives `2,728` clean rows (`1,475` safe, `1,253` vulnerable; `45.9311%` positive; `2,067` commits).
- **Overlap note:** Devign has `79` duplicate rows (`0.2892%`), `76` internal conflict hashes, `8 / 10 / 1` intra-split overlaps, and shares `32` hashes + `2` commits with PrimeVul `validation`/`test`.

---

### 2.4 CVEfixes (Deferred)
- https://github.com/secureIT-project/CVEfixes (~`12.7 GB` `.zip` / `59.1 GB` HF) remains deferred until end-to-end training, ONNX export, and Rust inference run cleanly on PrimeVul + BigVul + Devign.

---

## 3. Measured Overlap & Lower-Bound Audit (`2026-12-27`)

Normalization: `whitespace_collapse_sha256` (`" ".join(code.split())` -> SHA-256).

> **Lower-Bound Caveat:** Exact whitespace-normalized hashing and exact-hash purging detect identical or reformatted functions only; they miss variable renames, small edits, and paired commit fixes. Counts below and exact-hash purging are a **strict lower bound on contamination**, reinforced by project-scoped normalized commit purging. Also note major class imbalance (`2.674%` PrimeVul vs. `45.611%` Devign) and length differences across datasets — use **PR-AUC** as primary metric and check label rates by function-length bucket during EDA.

### 3.1 Within-Dataset Hygiene

| Dataset | Total Rows | Unique Hashes | Duplicate Rows | Label Conflicts | `train ∩ val` | `train ∩ test` | `val ∩ test` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `devign` | 27,318 | 27,239 | 79 (0.2892%) | 76 | 8 | 10 | 1 |
| `bigvul` | 217,007 | 163,636 | 53,371 (24.5941%) | 916 | 23,975 | 24,095 | 2,933 |
| `primevul` | 224,533 | 224,533 | 0 (0.0%) | 0 | 0 | 0 | 0 |

### 3.2 Cross-Dataset Pairwise Overlap & Global Union

- **Combined rows across all 3 datasets:** `468,858` | **Union unique hashes:** `335,217` | **Shared across all 3:** `280`
- **Union conflicting-label hashes:** `1,107` across training pools (`primevul[train] ∪ bigvul`); `1,450` across all 3 datasets.

| Pair (`A vs B`) | Shared Hashes | Rows `A ∈ B` | Rows `B ∈ A` | Agreed `0` | Agreed `1` | Disagreed (`0` vs `1`) | Intra-Dataset Ambiguous | Union Conflicts (`mask_a \| mask_b == 3`) | Key `train -> test` Leak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `devign vs bigvul` | 330 | 332 (1.2153%) | 450 (0.2074%) | 134 | 19 | 168 | 9 | **177** | `devign[train] ∩ bigvul[test]=61`, `bigvul[train] ∩ devign[test]=42` |
| `devign vs primevul` | 458 | 460 (1.6839%) | 458 (0.2040%) | 198 | 34 | 224 | 2 | **226** | `devign[train] ∩ primevul[test]=13`, `primevul[train] ∩ devign[test]=59` |
| `bigvul vs primevul` | 79,683 | 106,883 (49.2532%) | 79,683 (35.4883%) | 77,233 | 1,814 | 215 | 421 | **636** | `bigvul[train] ∩ primevul[test]=798`, `primevul[train] ∩ bigvul[test]=15,708` |

---

## 4. Locked Cleaning Policies & Computed Cleaning Results (`2026-12-22` Lock, `2026-12-27` Verified)

> **Pre-registration statement:** Both policies below were decided on **`2026-12-22` before any model training, tuning, or evaluation results existed** and verified by `clean.py` on `2026-12-27`.

### Policy 1 — Conflicting Labels
- Drop every row in all training pools whose normalized hash has `{0, 1}` within its dataset OR `{0, 1}` across the union of datasets (no PrimeVul precedence). Leave PrimeVul `validation` and `test` completely untouched (`0` conflicts in both).

### Policy 2 — Evaluation Isolation & Leak-Free Splits
- Keep PrimeVul `validation` (`23,948`) and `test` (`24,788`) untouched as primary benchmark, and keep Devign (`27,318`) strictly external (reported both standard and with `FFmpeg`/`qemu` removed from training).
- Purge from every training pool any row whose normalized hash, normalized `commit`, OR `(project, normalized_commit)` matches any row in `primevul[validation]`, `primevul[test]`, or `devign`.
- Deduplicate within cleaned training pools by normalized hash (`bigvul_clean`). Task 2 will also save the checksummed validation/test hash manifests with an immutability test.

### Computed Cleaning Waterfall (`ml/data/clean/cleaning_manifest.json`)

| Output File | Input Rows | Intra Conflict Drop | Cross Union Conflict Drop | Eval Hash Drop | Eval Commit/PC Drop | Within-Pool Dup Drop | Total Removed | Kept Rows | Positive Rate | Clean Without `FFmpeg`/`qemu` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `primevul_train_clean.parquet` | 175,797 | 0 | 794 | 211 | 2,569 | 0 | **3,574 (2.033%)** | **172,223** | 2.5902% (4,461 pos) | **167,504** |
| `bigvul_clean.parquet` | 217,007 | 2,307 | 478 | 3,643 | 2,986 | 50,173 | **59,587 (27.4586%)** | **157,420** | 5.0521% (7,953 pos) | **154,942** |

Post-clean verification confirmed **`0` leaked eval hashes**, **`0` leaked eval commits**, and **`0` internal label conflicts** in both cleaned training files.

---

## 5. Secondary Experiment Plan: Cross-Project Generalization (`FFmpeg` ↔ `qemu` on Devign)

> **Clearly Labelled Secondary Experiment:** Evaluates zero-shot cross-repository transfer between Devign's two projects using **Devign rows only** (never training on PrimeVul/BigVul and never tuning primary benchmark settings on Devign).

- **Source rows:** Uses the exact same cleaned Devign set (`devign_scoring`, `27,163` rows total across `FFmpeg` and `qemu`; conflict hashes and same-label duplicates removed by keeping smallest `id`).
- **`FFmpeg -> qemu`:** Split cleaned Devign `FFmpeg` by `(project, normalized_commit)` group (~85%/15% seeded hash split) and test on cleaned Devign `qemu`.
- **`qemu -> FFmpeg`:** Symmetric direction training/validating on cleaned Devign `qemu` and testing on cleaned Devign `FFmpeg`.
- **Methodological Limit:** Contains only **`N = 2` project groups** with ~45.6% class balance vs. 2.67% in PrimeVul; high-variance domain-shift diagnostic only.
