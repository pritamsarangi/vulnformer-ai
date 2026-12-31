# VulnFormer AI 🛡️⚡

**A fast, private, on-device ML triage tool that flags risky C/C++ functions (memory-safety bugs) while you type, plus a rigorous study of how to make the model fast.**

Built with PyTorch, LoRA, ONNX Runtime, INT8 quantization, a Rust inference engine, a Rust language server, and a thin VS Code extension.

> **How to read this file.** It has three audiences: (1) **you** (Pritam), who is learning every tool as you go; (2) **the AI coding agent** (Antigravity) that helps you build; (3) **reviewers/interviewers** who will read the finished repo. Section 3 ("Rules for the AI agent") is the most important section for keeping the agent honest.

---

## 1. What we are building (plain language)

Compilers tell a developer when code is **invalid**. They do not tell a developer when valid code is **dangerous**. Examples that compile fine but are security bugs: an unchecked `memcpy` length, an off-by-one in a loop, reading memory after `free`.

VulnFormer does four things:

1. **Learns** (in Python) to judge whether a C/C++ *function* looks vulnerable, by training and comparing three models.
2. **Optimizes** the best model (ONNX, FP16, INT8) and measures *exactly* what speed, memory, and accuracy you gain or lose.
3. **Runs** the optimized model inside a **Rust** engine, with no Python needed.
4. **Delivers** it as a local **VS Code extension** that underlines risky functions as you write, explains why, and lets the developer dismiss the warning. Nothing leaves the developer's machine.

### What this is NOT (be honest, in the repo and in interviews)

- It does **not** replace CodeQL, Semgrep, cppcheck, or a security audit. Those are precise rule-based analyzers.
- It does **not** catch compile errors. The compiler and `clangd` already do that instantly.
- It is a **fast, local, learning-based second opinion that ranks which functions deserve a human look first.**
- It will have false positives and misses. Reporting that honestly is a feature, not a weakness.

### Why this project exists (the career logic)

The target employers (NVIDIA, AMD, Intel, Microsoft, Google) hire AI engineers mainly for **performance engineering**: making models run fast and small on real hardware. So the **center of gravity of this project is Phase 3 and Phase 4** (optimization and the Rust engine). The vulnerability task is the *use case* that makes the optimization necessary: a warning that appears 3 seconds after each keystroke is useless, so the model **must** be fast.

---

## 2. Final architecture

```
 C/C++ source file in VS Code
            │  (on save / debounced typing)
            ▼
 ┌──────────────────────────────┐
 │ VS Code extension (TypeScript)│  thin client: shows warnings, hover, quick-fix menu
 └──────────────┬───────────────┘
                │ Language Server Protocol (LSP) over stdio
                ▼
 ┌──────────────────────────────┐
 │ Rust language server          │
 │  1. tree-sitter: split file into functions
 │  2. tokenizers: turn code into token IDs
 │  3. ort (ONNX Runtime): run INT8 model
 │  4. explanation: which lines mattered
 └──────────────┬───────────────┘
                │ reads
                ▼
        model.int8.onnx  +  tokenizer.json   (produced by the Python pipeline)
```

Training and analysis happen offline in Python. **Python is not needed at run time.**

---

## 3. Rules for the AI agent (Antigravity) , READ THIS FIRST

> **Pritam: paste this entire section into the agent's rules/instructions (check Antigravity's settings for where custom rules or project instructions go), and also paste it at the start of any new session.** AI agents make confident mistakes. These rules exist to catch them.

You are helping a developer who is **new to ML** and is building this project partly to **learn**. Follow these rules without exception.

**Honesty and verification**
1. **Never fabricate results.** Every metric, latency number, or accuracy figure must come from a script you actually ran, saved to a file (`results/*.json|csv`) together with the git commit hash and hardware info. Never type numbers by hand into docs. If you did not run it, say "not run yet."
2. **Never invent URLs, dataset names, library functions, or API signatures.** If unsure whether a function exists or how a library version behaves, check the installed version (`pip show`, `cargo tree`, `--help`, official docs) and say what you verified. Libraries such as `ort` (Rust) and `peft` change their APIs between versions.
3. **Do not claim a task is "done" without evidence.** Show the actual command output of tests/benchmarks. "It should work" is not acceptable.
4. **If a dataset cannot be downloaded, STOP and report it.** Never generate fake or synthetic data to fill the gap without being explicitly told to.
5. **Say "I don't know" or "I'm not sure"** when that is true. A flagged uncertainty is more useful than a confident guess.

**Scope and safety**
6. **Work on ONE phase (or one numbered task) at a time.** Stop at the end of each task, summarize, and wait for the user.
7. **Do not add dependencies, delete files, rename folders, or change the plan without asking first** and explaining why.
8. **Never touch the test set** until the final evaluation step of a phase. Any code that reads test data during training or tuning is a bug.
9. Keep secrets, tokens, and personal paths out of the repo. Pin dependency versions (`requirements.txt` / `Cargo.lock`).
10. Make small commits with clear messages. Never commit datasets, model weights, or large binaries to git (use `.gitignore`; document how to download or regenerate).

**Teaching and learning (the user must be able to defend every line in an interview)**
11. **Before writing code**, explain in plain language: what we're about to do, why, and what concepts it uses. **After writing code**, explain what each file/function does.
12. **FULL-CODE MODE: give complete, working code, and explain it.**
    - For every task, provide the **complete code**: whole files or whole functions, with all imports, and **no placeholders** (`...`, `TODO`, "rest of the code here") and **no pseudocode** standing in for real code.
    - State the **exact file path** for each piece of code. By default, present the code **in the chat** for the user to paste into the file. **Create or edit project files directly only when the user says so in the current message** (for example, "apply it").
    - **Explain every block of code** in plain language: what it does, why it is written that way, and which concept it relies on.
    - **No hints-first approach.** When something is wrong, give the corrected code directly, together with the explanation in rule 12a.
    - **Run the code when you are able to** (tests, scripts) and show the real output before calling it working. If you could not run it, say so plainly.
    - Shell commands to run (install, test, git) are given as text for the user to run.

12a. **How to explain bugs and errors (accuracy matters more than speed).** Every bug, error, or unexpected result must be handled in this order:
    1. Quote the **actual error message / traceback** or describe the **actual wrong behavior** (with the real values if available).
    2. Identify the **exact file and line** responsible.
    3. Explain the **mechanism**: *why* that line causes that behavior, step by step, in plain language (for example, "this layer expects shape `[batch, 512]` but receives `[batch, 256]` because the tokenizer's `max_length` was 256").
    4. Give the **corrected code**.
    5. Explain **why the fix works**, and give a command or check that proves it, with its real output.
    6. **Separate verified facts from suspicions.** If the cause is uncertain, say so, list the candidate causes, and give the quickest test that tells them apart. **Never present a guess as a fact.**

13. When the user asks "why", answer in plain language with a small example, not jargon.
14. Maintain `docs/LOGBOOK.md`: after each session add what was done, what was decided and why, what broke, and what's next. (The **user** writes the entries in their own words; the agent may suggest what to record.)

### Task format the agent must use (full-code mode)

Whenever the agent hands out a coding task, it must use exactly this structure:

1. **Goal:** one sentence on what this piece does and why it exists.
2. **Concepts to understand first:** the 2-4 ideas needed, each explained in plain language with a tiny example.
3. **File location:** exact path, e.g. `ml/src/vulnformer/data/splits.py` (say whether to create a new file or add to an existing one).
4. **Complete code:** the full file or function, with all imports, runnable as given. No placeholders, no pseudocode.
5. **Explanation:** a block-by-block walkthrough of what the code does and why each decision was made.
6. **Tests:** complete test code and the file it goes in.
7. **How to run it:** the exact command, and the **real output** (or, if the agent could not run it, an explicit statement of that plus a description of what correct output looks like, without invented numbers).
8. **Common mistakes and why they happen:** 2-3 pitfalls with their root causes.
9. **Git step:** which branch this belongs on and a suggested commit message (see the Git workflow section).
10. **Understanding check:** 3 short questions about the code just delivered. The user answers in their own words and the agent corrects any mistakes. This keeps you able to defend every line in an interview.

After the code is in place, the agent also **reviews it**: correctness, edge cases, leakage risks, style, and what a reviewer would question.

---

## 4. Repository structure

```
vulnformer-ai/
├── README.md
├── LICENSE
├── .gitignore
├── .gitattributes
├── .github/
│   ├── workflows/            # CI (GitHub Actions)
│   ├── ISSUE_TEMPLATE/
│   └── pull_request_template.md
├── docs/
│   ├── LOGBOOK.md            # running diary of decisions (agent updates each session)
│   ├── DATASETS.md           # source, license, version/hash of every dataset used
│   └── REPORT.md             # final write-up (Phase 6)
├── ml/
│   ├── data/                 # raw/ and processed/ (gitignored); scripts to rebuild
│   ├── src/vulnformer/       # python package: data, splits, models, train, eval, explain
│   ├── notebooks/            # EDA and exploration only
│   ├── tests/                # leakage tests, metric tests, shape tests
│   ├── configs/              # one YAML per experiment (seeds, hyperparameters)
│   └── export/               # ONNX export + quantization scripts
├── bench/                    # benchmark harness + results (json/csv) + plotting scripts
├── engine/                   # Rust: inference engine + language server (Cargo workspace)
├── extension/                # TypeScript VS Code extension (thin client)
└── scripts/                  # env capture, download helpers
```

Windows note: repo lives at `C:\NLP\vulnformer-ai`. Many ML and Rust tools work smoother under **WSL2**. Decide once and stay consistent; record the choice in the LOGBOOK.

---

## 4A. Git and GitHub workflow (professional, using GitHub Desktop)

### The key decision: ONE repository, one branch per feature (not one repo per feature)

A **new repository for every feature is not how professional teams work**, and it would hurt you:

- Your commit history, issues, and releases get scattered across many repos, so nobody can follow the story of the project.
- Tests and CI can't check that the pieces work **together** (for example, that the Rust engine matches the Python model), and that integration is the whole point.
- Recruiters and interviewers open **one** repo. One polished repo with a clean history beats ten half-empty ones.

What professionals do instead: **one repo (`vulnformer-ai`) + a short-lived branch per feature + a pull request (PR) to merge it.** Each feature still gets its own clearly named unit of work and its own review record, which is what you actually want.

*Later exception:* if the Rust engine grows into a reusable library other people would use on its own, you can split it into its own repo then. Don't start that way.

### Branching model

- `main` is **always working**. Never commit directly to `main` after Phase 0 setup.
- One branch per task, branched from the latest `main`. Names: `feat/phase1-data-ingestion`, `feat/phase2-bilstm`, `fix/split-leak-check`, `docs/readme-update`, `exp/lora-rank-sweep`.
- Keep branches **small and short-lived** (days, not weeks). Small PRs are easier to review and to explain.

### Commit messages ("Conventional Commits")

Format: `type: short summary in present tense`

- `feat:` new capability, `fix:` bug fix, `docs:` documentation, `test:` tests, `refactor:` restructuring, `perf:` speed/memory improvement, `chore:` tooling and housekeeping.
- Examples: `feat: add BigVul loader with common schema`, `test: fail when a project appears in two splits`, `perf: add INT8 dynamic quantization script`.
- One logical change per commit. Commit often. Don't commit broken code to a shared branch.

### Issues, milestones, and pull requests

- Create a **Milestone** per phase (e.g., "Phase 1: Data and baselines").
- Create an **Issue** per feature/task, with a short description and a checklist of "done when" items. Assign it to the milestone.
- Open a **Pull Request** for each branch. Write what changed, why, how you tested it, and the line `Closes #<issue number>` so the issue closes automatically on merge.
- Even though you're solo, **review your own PR** before merging: read the diff on GitHub. This catches mistakes and builds a visible professional history.
- Merge with **Squash and merge** (clean history, one commit per feature) unless you have a reason to keep the individual commits.

### Step-by-step with GitHub Desktop

**One-time setup**
1. In GitHub Desktop: **File → Add local repository…** and choose `C:\NLP\vulnformer-ai`. If it says the folder is not a Git repository, choose **create a repository** there (or use **File → New repository…**).
2. Add `README.md`, a `.gitignore` (Python template, then add Rust and Node entries), a `LICENSE` (MIT or Apache-2.0), and a `.gitattributes` containing `* text=auto` (avoids Windows/Linux line-ending noise).
3. Make the first commit on `main`: `chore: initial repository setup`.
4. Click **Publish repository**. Start **private** if you prefer; plan to make it **public** before applying for jobs.
5. On github.com, add repository topics (e.g., `machine-learning`, `rust`, `onnx`, `vscode-extension`, `security`) and a one-line description.

**For every feature (the loop you repeat)**
1. In Desktop, make sure **Current Branch = `main`**, then click **Fetch origin / Pull origin** to get the latest.
2. **Current Branch → New Branch**, name it (e.g., `feat/phase1-data-ingestion`), base it on `main`.
3. Write your code in your editor. Run your tests locally.
4. Back in Desktop, review the changed files (left panel) and read each diff to confirm only what you intended changed. Tick the files to include.
5. Write the commit **summary** (conventional format) and a short **description** if helpful. Click **Commit to <branch>**. Repeat in small steps.
6. Click **Publish branch** the first time, then **Push origin** after later commits.
7. Click **Create Pull Request** (Desktop opens GitHub in your browser). Fill in the PR description, link the issue with `Closes #n`, and read the "Files changed" tab.
8. When CI passes (once CI exists), **Squash and merge** on GitHub, then **Delete branch**.
9. Back in Desktop: switch to `main`, **Pull origin**. Start the next feature from here.

### What must NEVER be committed

- Datasets, model weights (`.pt`, `.onnx`, `.safetensors`), checkpoints, `results` raw dumps that are huge, virtual environments (`.venv/`), Rust `target/`, `node_modules/`, `.env` files, API keys, personal data.
- GitHub **rejects files larger than 100 MB**, and large files in history are painful to remove. Put weights on the **Hugging Face Hub** (or GitHub Releases) and document the download in `docs/DATASETS.md` / the README. Use **Git LFS** only if you truly need big files in the repo.
- If a secret is ever committed by mistake: **rotate (revoke and replace) the secret immediately**. Deleting it in a later commit is not enough, because it stays in history.

### Protecting `main`, CI, and releases

- Once CI exists, enable a **branch protection rule** on `main` (require a pull request and passing checks). Availability for private repos depends on your GitHub plan; if unavailable, make the repo public or just follow the discipline manually.
- **GitHub Actions** runs Python tests (including the leakage tests), Rust tests (including parity tests), and lint on every PR.
- Tag milestones as releases: `v0.1.0` after Phase 1, `v0.2.0` after Phase 2, and so on. Attach the packaged `.vsix` extension to the final release. Keep a short `CHANGELOG.md`.
- The finished repo front page should have: a one-line pitch, a demo GIF, an architecture diagram, install steps, headline benchmark numbers (generated, not typed), a Limitations section, and the license.

### Optional but valuable

Learn these CLI commands alongside Desktop, since tools, CI, and AI agents use them: `git status`, `git log --oneline`, `git diff`, `git switch -c <branch>`, `git restore`, and how to resolve a merge conflict. Desktop covers 90% of daily work; the CLI helps when something goes wrong.

---

## 5. Reproducibility and honesty standards (apply to EVERY phase)

- **Seeds:** fix random seeds (Python, NumPy, PyTorch) and store them in each experiment's config.
- **Environment capture:** `scripts/capture_env.py` saves Python/CUDA/driver/PyTorch/library versions, CPU and GPU model into every results file.
- **One config per experiment**, and results saved next to the config that produced them.
- **Report mean ± spread** over at least 3 seeds for the main models where compute allows (say clearly if not).
- **No test-set tuning.** Choose thresholds and hyperparameters on the validation split only.
- **Report negative results.** If cross-project F1 collapses, publish that; it is the known behavior in this field.

---

## 6. Phases (detailed)

> **Working mode for every phase:** the AI agent provides **complete, working code** with explanations (rule 12), and explains every bug with a verified root cause (rule 12a). You paste the code into the file it names, run it, and read the explanation until you can describe it yourself. Every feature also follows the Git loop in **Section 4A**: issue -> branch -> commits -> pull request -> merge. The "(USER writes ...)" tags below mark the pieces that matter most in interviews, so make sure you can explain those line by line (the agent's understanding check at the end of each task is there for this).

Each phase has: **Why**, **What you'll learn**, **Tasks**, **Done when**, and **Be able to explain**. Time estimates assume roughly 10–15 focused hours a week and will vary.

### Phase 0, Environment and repo hygiene ✅ (mostly done)

- [x] Repo initialized, CUDA verified (`PyTorch 2.14.1+cu130` on `NVIDIA RTX 3050`, 4 GB VRAM). Re-verify with a tiny script and record the output in the LOGBOOK.
- [x] Add `.gitignore`, `requirements.txt` (pinned), `requirements-dev.txt` (pinned), `.editorconfig`, `scripts/capture_env.py`, `docs/LOGBOOK.md`.
- [x] Decide Windows-native vs WSL2 and record it (`Windows-native` at `C:\NLP\vulnformer-ai`, PowerShell).
- [ ] Complete the one-time Git/GitHub setup in **Section 4A** (license, `.gitignore`, `.gitattributes`, first commit, publish, milestones for each phase, issue and PR templates).

**Done when:** a fresh clone plus the README instructions reproduces the environment check.

---

### Phase 1, Data, leak-free splits, and baselines (≈ 1–3 weeks)

**Why:** Every later number is only as trustworthy as the data and the split. This phase prevents the most common way vulnerability-detection papers fool themselves.

**What you'll learn:** what the datasets really contain, data leakage, class imbalance, evaluation metrics, and why a dumb baseline matters.

**Datasets (verify each source and license; record in `docs/DATASETS.md`)**
- **PrimeVul**, the cleaner, deduplicated set with careful labels and time-aware splits. **Primary evaluation set.**
- **BigVul** and **CVEfixes**, large, noisier, function-level sets built from real CVE-fix commits. Useful for scale and for studying label noise.
- **Devign** (released subsets are **FFmpeg and QEMU**, not the Linux kernel). Used for **cross-project** evaluation.
- Do **not** assume sizes from memory. Report real counts from your own EDA (BigVul is heavily imbalanced, roughly single-digit % vulnerable; confirm).

**Tasks**
1. **Ingestion scripts** that download/load each dataset into one common schema: `id, project, commit, language, function_code, label, (cve_id, date if available)`.
2. **Cleaning:** drop empty/trivially short functions, normalize whitespace, and **deduplicate** by hashing normalized code. Count how many duplicates you removed and report it.
3. **Leak-free splitting (USER writes the core logic):**
   - Group by **project** (and commit) so no project appears in more than one of train/val/test.
   - Ensure **no identical (deduplicated) function** appears across splits.
   - Where dates exist, also build a **time-based** split (train on older, test on newer).
   - Cross-project setup: train on dataset A, test on dataset B.
4. **Leakage tests** (`ml/tests/`): automated tests that fail if a project, commit, or code-hash appears in two splits. These run in CI forever.
5. **EDA notebook:** class balance, function length distribution (in tokens), per-project counts, label-noise spot checks (read ~30 random "vulnerable" samples yourself).
6. **Baselines:**
   - **Rule baseline:** regex rule sets (`classic`, `broad`) on comment-stripped C/C++ code. This tells you whether ML adds anything over simple grep.
   - **Length-only sanity baseline:** Logistic Regression on `log1p(approx_tokens)` to expose length confounding directly.
   - **TF-IDF + Logistic Regression** on code tokens (scikit-learn).
7. **Metric functions (USER writes):** precision, recall, F1, **FPR**, **PR-AUC**, confusion matrix, and **Recall@top-K functions per file** (the metric a developer actually feels).

**Done when:** splits are reproducible from one command, leakage tests pass, baselines are evaluated with all metrics on val (from `main` after merging) and (once, at the end) test, and EDA findings are in the LOGBOOK. **`length_only` and the regex baselines (`classic`, `broad`) must appear in the final report (`docs/REPORT.md`) as the mandatory floor baselines that every later model has to beat.**

**Be able to explain:** What is data leakage and how did you prevent it? Why PR-AUC instead of accuracy? Why is a rule baseline in the report?

---

### Phase 2, Models, evaluation, and explanation (≈ 3–5 weeks)

**Why:** This is the core ML work and the proof you understand transformers instead of just calling a library.

**What you'll learn:** the training loop, recurrent vs attention models, pretrained models, LoRA, mixed precision, explainability.

**Tasks (in this order; do not skip ahead)**
1. **Tokenization for code.** Start with a simple code-aware tokenizer for the BiLSTM and scratch Transformer; use CodeBERT's own tokenizer for CodeBERT. Decide and document the max sequence length and the long-function strategy (truncate vs sliding window vs filter). Report how many functions are affected.
2. **Model A: BiLSTM (USER writes the training loop).** Embedding → BiLSTM → pooling → classifier. This is your neural baseline.
3. **Model B: Transformer encoder from scratch (USER writes it).** Token + positional embeddings, multi-head self-attention, feed-forward blocks, layer norm, residuals, classification head. Keep it small enough for 4 GB VRAM. Write unit tests for tensor shapes and the attention mask.
4. **Model C: LoRA fine-tuned CodeBERT** (`microsoft/codebert-base`, via Hugging Face `transformers` + `peft`).
   - FP16/mixed precision, small batch (e.g., 4–8), **gradient accumulation**, **gradient checkpointing**, to fit 4 GB. Verify exact settings by running, not by assuming.
   - Record trainable-parameter count (should be a small fraction of 125M).
5. **Class imbalance:** use weighted loss (or focal loss). Compare at least two strategies. **Never resample the validation or test sets.**
6. **Threshold selection** on the validation set (e.g., the threshold giving a target precision). Freeze it before touching test.
7. **Evaluation** of all models + baselines on: in-project test, **cross-project** test (e.g., Devign), and a time-based split if available. Report F1, PR-AUC, recall, FPR, and Recall@top-K per file, **always comparing against `length_only` and the regex baselines (`classic`, `broad`) as the mandatory models to beat.**
8. **Explainability:**
   - Attention weights (last-layer or attention rollout) mapped to tokens and then to **source lines**.
   - **Integrated Gradients** (Captum) as a second, more faithful method.
   - A simple **occlusion** check (remove a line, see the score change) as a sanity test.
   - Compare the three on a few known-vulnerable functions, and *state honestly* where they disagree. Attention alone is not proof of explanation.
9. **Error analysis:** read 20 false positives and 20 false negatives and write down patterns.

**Done when:** one comparison table (all models × all evaluation settings, with seeds, including `length_only` and the regex baselines as mandatory floor models to beat) exists in `results/`, generated by script, and the error analysis is written.

**Be able to explain:** How does self-attention work? What does LoRA freeze and train? Why can't you trust attention weights blindly? Why did cross-project performance drop?

---

### Phase 3, Inference optimization (≈ 2–3 weeks) ⭐ **Core of the project for NVIDIA/AMD**

**Why:** Hardware companies care about *where time and memory go* and how to fix it. This phase produces the result that makes the project stand out.

**What you'll learn:** ONNX, graph optimization, FP16, INT8 quantization and calibration, profiling, benchmarking methodology.

**Tasks**
1. **Export** the best model to **ONNX** (`opset` chosen and documented). Support **dynamic axes** for batch size and sequence length. Verify numerically: PyTorch output vs ONNX Runtime output must match within a stated tolerance.
2. **Runtimes to compare** (each is a column in the final table):
   - PyTorch FP32 (CPU and GPU)
   - ONNX Runtime FP32 (CPU, and CUDA execution provider)
   - ONNX Runtime **FP16** on GPU
   - ONNX Runtime **INT8** (dynamic quantization first; then static quantization with a **calibration** set drawn from the *training* split)
   - *Optional (GPU):* ONNX Runtime **TensorRT** execution provider, if it installs cleanly on your setup
   - *Skipped (CPU):* **OpenVINO** — skipped because the benchmark host CPU is **AMD Ryzen 7 5800HS** (not Intel). Do not benchmark OpenVINO CPU.
3. **Benchmark harness (USER writes the core):**
   - Warm-up runs excluded from measurement; then ≥ 1000 timed runs per configuration.
   - Batch sizes 1, 8, 32; sequence-length buckets (e.g., 128/256/512).
   - Report **P50 / P95 / P99 latency, throughput, peak memory, model file size**.
   - Measure with a monotonic high-resolution timer; synchronize the GPU before stopping the clock (otherwise GPU timings are wrong).
   - Save raw timings, not just summaries.
4. **Accuracy after optimization:** evaluate every variant on the same test set; report **F1 delta**, PR-AUC delta, and **prediction agreement** with the FP32 model.
5. **Profile and explain** (the part interviewers love):
   - Use **NVIDIA Nsight Systems** (and/or PyTorch Profiler) on the GPU run. Identify the biggest time consumers.
   - For each speedup, write *why* it happened (e.g., smaller memory traffic, fused operators, tensor-core use) and *what you measured to prove it*, not just what you assumed.
6. **Analysis chart set:** latency vs accuracy trade-off plot, size vs latency, batch-size scaling.

**Done when:** `bench/results/` contains machine-generated results for every runtime, and `docs/REPORT.md` has a draft "Optimization study" section explaining each finding with evidence.

**Be able to explain:** What does INT8 quantization change, and what is calibration for? Why synchronize the GPU before timing? Why is P99 more important than the average? Was your workload compute-bound or memory-bound, and how do you know?

---

### Phase 4, Rust inference engine (≈ 2–4 weeks)

**Why:** Shows systems skills and builds the runtime that the editor tool will use. Also your first real Rust project, so it deliberately starts small.

**What you'll learn:** Rust ownership/borrowing basics, Cargo workspaces, FFI-based crates, parity testing.

**Prerequisite:** work through *The Rust Programming Language* book (ownership, structs, enums, error handling, traits) in parallel during Phases 1–3, about 30 minutes per day.

**Tasks**
1. Cargo workspace in `engine/`.
2. Load the exported `model.int8.onnx` using the **`ort`** crate (verify the version and its API against current docs; the API has changed across versions).
3. Tokenize in Rust with Hugging Face's **`tokenizers`** crate, using the *same* `tokenizer.json` the Python side used.
4. **Parity tests (mandatory):** for a fixed set of inputs, Rust tokens/IDs must equal Python's, and Rust model outputs must match Python ONNX Runtime within a stated tolerance (FP32), and label agreement for INT8.
5. A small CLI: `vulnformer-cli score file.c` prints per-function scores.
6. **Benchmark Rust vs Python** (same model, same inputs, same machine): latency percentiles, memory, startup time. Report honestly; Rust may not be faster for the model call itself (ONNX Runtime does the heavy lifting), but startup time and memory are likely better. Measure; don't assume.

**Done when:** parity tests pass in CI and the Rust-vs-Python table is generated by script.

**Be able to explain:** Why do parity tests matter? What does Rust's ownership model prevent? Where does the time actually go in the Rust path?

---

### Phase 5, Language server and VS Code extension (≈ 2–3 weeks, keep it THIN)

**Why:** Turns the project into something a real developer can install, which is what makes the impact visible.

**Key terms:** **LSP (Language Server Protocol):** a standard way for an editor to talk to a background program that analyzes code. **Diagnostics:** the squiggles and entries in the Problems panel. **Code Actions:** the lightbulb quick-fix menu. **tree-sitter:** a fast parser used here to split a file into functions.

**Tasks**
1. **Function extraction** in Rust with `tree-sitter` (+ the C/C++ grammars). Test on files with macros, nested braces, and syntax errors (it must not crash on half-typed code).
2. **Language server** (Rust, `tower-lsp` or an equivalent verified crate):
   - Analyze on **save** first; add **debounced on-type** analysis only if latency allows.
   - Publish a **Warning** diagnostic per flagged function with `source: "VulnFormer"` and a confidence value.
   - **Hover** shows a short explanation and the highlighted suspicious lines.
   - **Code Actions:** *Dismiss this warning* (remembered), *Show explanation*.
   - Settings: sensitivity threshold, enable/disable.
3. **VS Code extension** (TypeScript), minimal: starts the Rust server over stdio using `vscode-languageclient`, contributes settings, and nothing else. Learn just enough TypeScript for this.
4. **Latency budget:** measure end-to-end time from save to warning on a typical file. Set a target (e.g., well under a second on CPU) and report what you actually achieve.
5. **Privacy:** the server makes **no network calls**. Document this and add a test or code-review checklist item for it.
6. **Real-world check:** run the extension on 2–3 open-source C projects (not in your training data). Record what it flags, and honestly categorize the first ~30 warnings as useful / false alarm / unclear.

**Done when:** a screen recording shows install → open a C file → warning appears → hover explanation → dismiss.

**Be able to explain:** What is LSP and why use it instead of a custom protocol? Why does the server run locally? How do you handle half-typed, syntactically broken code?

---

### Phase 6, Release, report, and polish (≈ 1–2 weeks)

- **CI (GitHub Actions):** run Python tests (including leakage tests), Rust tests (including parity tests), and lint. Do not run full training in CI.
- **Docs:** clear install instructions, architecture diagram, and a "Limitations" section.
- **`docs/REPORT.md`:** problem, datasets and leakage handling, model comparison (explicitly listing `length_only` and regex `classic`/`broad` baselines as the models every later model must beat), optimization study, Rust engine, extension, real-world check, limitations, future work. Every number links to its results file.
- **Package** the extension (`vsce`) and publish to GitHub Releases; the VS Code Marketplace is optional.
- **Demo GIF** at the top of this README and a 3–5 minute write-up/blog post.
- Resume bullets only with **measured** numbers from `results/`.

---

## 7. Stretch goals (only after Phases 1–5 work end to end)

- "Suggest fix": send a flagged function to an LLM API, show the proposed change as a diff, apply only if the developer accepts. (This is also your bridge into Generative AI.)
- C++ comparison runtime (kept only as a benchmark point for hardware-oriented roles).
- TensorRT-specific tuning; a custom CUDA kernel experiment for one operation.
- Feedback logging (local only) to measure how often developers dismiss warnings.
- Trying a larger code model, if hardware allows.

## 8. Explicitly cut from the original plan (and why)

PostgreSQL row-level security, rate limiting, WebSockets, Prometheus telemetry, FastAPI gateway, and the Flutter Web studio. They are web-backend skills that don't help for ML-performance roles, and the VS Code extension replaces the UI. Don't add them back until everything above is finished.

## 9. How you (Pritam) should verify the agent's work

After every task, before moving on:

1. **Run it yourself.** Don't trust "tests pass" without seeing the output.
2. **Read the diff** and make the agent explain any line you can't explain in your own words.
3. **Check the numbers have a source file** in `results/` and a matching commit hash.
4. **Check no test data leaked** into training or threshold tuning.
5. **Ask:** "What could be wrong with this result?" A good answer lists real risks.
6. **Spot-check library calls** against the official docs, since agents often invent function names or use outdated APIs.
7. Update your own notes in `docs/LOGBOOK.md` in your own words. If you can't write it, you don't understand it yet.
8. **Check the agent only changed what you asked:** in GitHub Desktop, review every changed file in the diff. If a file changed that you did not expect, read the diff and discard (right-click -> Discard changes) anything unexpected.
9. **Check your branch and commit:** you're on a feature branch (not `main`), the commit message follows the convention, and no datasets, weights, or secrets are staged.

## 10. Interview readiness checklist (fill in as you finish each phase)

- [ ] Explain self-attention on a whiteboard with a code example.
- [ ] Explain leakage and show the test that prevents it.
- [ ] Explain LoRA, FP16 mixed precision, and INT8 calibration.
- [ ] Walk through a latency percentile table and a profiler trace and say why each change helped.
- [ ] Explain one Rust ownership/borrowing error you hit and how you fixed it.
- [ ] State the project's limitations and where it should *not* be trusted.

---

## Status

- [x] Phase 0: Repo initialized, CUDA verified (`PyTorch 2.14.1+cu130`, `NVIDIA RTX 3050`)
- [x] Phase 1: Data, leak-free splits, EDA, baselines *(validation frozen; one-time `--stage test` deferred until Phase 2 models are frozen)*
- [ ] Phase 2: BiLSTM vs scratch Transformer vs LoRA CodeBERT, evaluation, explainability
- [ ] Phase 3: ONNX / FP16 / INT8 optimization study and benchmarks ⭐
- [ ] Phase 4: Rust inference engine with parity tests
- [ ] Phase 5: Rust language server + thin VS Code extension
- [ ] Phase 6: CI, report, demo, release

---

## Local Setup (Windows-Native, PowerShell)

Verified target environment: Python `3.13.16`, PyTorch `2.14.1+cu130`, NVIDIA Driver `621.40` (RTX 3050 4 GB VRAM).

```powershell
# 1. Install PyTorch with CUDA 13.0 support first
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130

# 2. Install pinned project dependencies (or requirements-dev.txt for tests & notebooks)
pip install -r requirements-dev.txt

# 3. Verify GPU/CUDA environment and run unit tests
python scripts/capture_env.py --require-cuda
pytest ml/tests -v
```
