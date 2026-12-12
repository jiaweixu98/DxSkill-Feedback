# Running DxSkill

Run all commands from the checkout root. Use a versioned checkout because each audit reads the Git commit recorded when the run started. If you downloaded a ZIP, initialize the clean source directory with `git init`, `git add .`, and `git commit -m "DxSkill source"` before adding any local inputs. Git must have an author identity configured.

The following recipe uses the native skill catalog and skill reader. It illustrates a fresh training run, an audited frozen evaluation, and the empty baseline. The exact command line for any condition is visible with `--dry-run`.

## 1. Prepare the inputs

Activate the Harness environment from the [README](../README.md). Use an editable installation from a Git checkout so the audit can verify the source files against the recorded commit. Keep the archive outside the repository. Store generated splits, transcripts, skill libraries and diffs in approved storage. Split files contain patient identifiers, and even a Markdown trace can contain clinical text.

```bash
umask 077
export CDM_ARCHIVE=/absolute/path/to/mimic-cdm-1.1.zip
python scripts/paper.py prepare "$CDM_ARCHIVE"
```

This creates three private manifests. The wrapper verifies their [SHA-256 digests](../splits/SHA256SUMS) and leaves existing files untouched.

1. With seed 42, sample one admission per patient and assign 100 patients to training and 400 to a preliminary evaluation set.
2. Extend the training pool to 1,000 patients, keeping the first 100 in order and the preliminary set fixed.
3. With seed 20260924, draw the **400-patient test set** used in the paper. It matches the preliminary set's disease counts and excludes all 1,400 patients from the previous step.

The experiments below learn from the first **250** training patients. Evaluate intermediate checkpoints and the final library on the same test set, with the library frozen and feedback disabled. Never select a checkpoint based on test accuracy.

In `confirmation400-matchedmix-seed20260924.json`, the `holdout` field is the paper’s test set. The original commands and prompts use the same name.

## 2. Start and record the student server

The inference server runs on Linux with NVIDIA GPUs, vLLM, and the selected model. Use GPU IDs allocated to you. Each example uses one replica. Increase tensor parallelism with `--gpu-ids 0,1` or `--gpu-ids 0,1,2,3` if required. Use the same GPU list for recording.

Use a separate Python environment for serving. The [serving dependency freeze](../requirements/serving.lock.txt) records the Qwen Linux CUDA stack. Use a compatible vLLM build with Gemma 4 parsers for Gemma. The [agent environment](../requirements/harness.lock.txt) is separate. The following example uses the pinned Qwen vLLM wheel and the CUDA 12.9 PyTorch package index. Adjust the serving environment for the target driver and GPU.

```bash
python3.12 -m venv .venv-serving
source .venv-serving/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu129 \
  "$(grep '^vllm @ ' requirements/serving.lock.txt)" \
  "$(grep '^flashinfer-python==' requirements/serving.lock.txt)"
python -m pip install -e .
```

In the first serving terminal, start the Qwen student. The launcher binds to loopback, uses the revision pinned in the TOML config, and stays in the foreground.

```bash
python scripts/serving/local.py serve qwen --stage learn --seed 1 --gpu-ids 0
```

In another terminal, activate `.venv-serving` and record the live server once it is ready. This runs a synthetic request check and records the actual process flags, model revision, GPU list, engine seed and package versions. Use a new output directory on each restart.

```bash
source .venv-serving/bin/activate
python scripts/serving/local.py record qwen --stage learn --seed 1 --gpu-ids 0 \
  --output private/qwen-learn-1
```

The server must be visible to the recorder through Linux `/proc`. The recorder checks the configured revision and the live model ID. It does not independently hash model weights.

## 3. Learn and audit

Return to the Harness environment. This example selects F3. The wrapper stops at 250 cases, then audits that prefix of the larger training manifest. It does not automatically evaluate patients.

```bash
source .venv/bin/activate
python scripts/paper.py train F3 "$CDM_ARCHIVE" \
  --manifest private/qwen-learn-1/serving.json --output runs/F3-L1
```

For F1, F2 or F4, replace the condition and choose a new output directory. Start each independent learning run from an empty library. Keep the training order fixed. To resume an interrupted run, restore its original settings and append `--resume`. The source, split, model and serving checks protect the existing prefix.

### Teacher advice and teacher editing

Start a second server on a separate allocated GPU. Use the same serving procedure with profile `teacher`. It listens on port 8001 by default. Run the two commands in separate serving terminals.

```bash
python scripts/serving/local.py serve teacher --stage learn --seed 1 --gpu-ids 1
python scripts/serving/local.py record teacher --stage learn --seed 1 --gpu-ids 1 \
  --output private/teacher-learn-1
```

In the Harness environment choose one command per fresh experiment. The first asks for advice. The second gives the teacher the editing role.

```bash
python scripts/paper.py train F5 "$CDM_ARCHIVE" \
  --manifest private/qwen-learn-1/serving.json \
  --teacher-manifest private/teacher-learn-1/serving.json --output runs/F5-L1

python scripts/paper.py train F3 "$CDM_ARCHIVE" --teacher-edits \
  --manifest private/qwen-learn-1/serving.json \
  --teacher-manifest private/teacher-learn-1/serving.json --output runs/F3-editor-L1
```

For a Gemma student, replace the student server profile with `gemma`, add `--student gemma` to training and evaluation, and supply the matching manifests. Its [configuration files](../configs/gemma) use the same feedback modes with a shared reflection prompt. Teacher editing is exposed for Qwen F1–F3.

## 4. Freeze a library and evaluate

Restart the student in the evaluation profile and record it, using the two serving terminals as before. The teacher is unnecessary during evaluation.

```bash
python scripts/serving/local.py serve qwen --stage eval --seed 0 --gpu-ids 0
python scripts/serving/local.py record qwen --stage eval --seed 0 --gpu-ids 0 \
  --output private/qwen-F3-L1-eval-0
```

In the Harness environment run the frozen evaluation. The wrapper resolves the published library using the number of **completed encounters**. Case 250 can retain an earlier skill version. It verifies the snapshot digest and runs the evaluation audit after inference.

```bash
python scripts/paper.py evaluate "$CDM_ARCHIVE" \
  --manifest private/qwen-F3-L1-eval-0/serving.json \
  --training runs/F3-L1 --checkpoint 250 --output runs/F3-L1-E0
```

The checkpoint options are 50, 100, 150 and 250. For the no-skill comparison, start a fresh evaluation server with the matching seed and record it under `private/qwen-empty-eval-0`.

```bash
python scripts/paper.py evaluate "$CDM_ARCHIVE" \
  --manifest private/qwen-empty-eval-0/serving.json \
  --empty --output runs/empty-E0
```

### Inspect an audited run

Each evaluation creates `summary.json` with aggregate metrics and `audit.json` with the verification record. To render an aggregate report for one run, execute the following command from the checkout root.

```bash
python -m scripts.evaluation.report runs/F3-L1-E0 --output runs/F3-L1-E0/report.md
```

The single-server examples above support this report and the paired comparison below. The older `compare.py`, `compare_seeds.py` and `experiments/repeat.py` utilities expect six replicas and additional local artifacts. The `compare_skills.py` utility requires per-seed evaluation plans. None of these extra inputs are needed for the workflow in this guide.

### Seeds and aggregation

Use learning engine seeds 1 and 2 to produce two independent libraries. For each library, evaluate with inference seeds 0 and 1, restarting and recording the server for each run. Changing a folder name does not change the seed. Average the two inference accuracies for a given library, then average the two library means. For the empty comparison, average the two inference accuracies. Include all 400 test patients in the denominator, including invalid and unfinished attempts.

### Compare two frozen libraries

Use the [paired comparison](../scripts/evaluation/paired.py) for two libraries scored on the same ordered patients with inference seeds 0 and 1. Supply the four audited directories from your local evaluations.

```bash
python -m scripts.evaluation.paired \
  --before runs/before-E0 runs/before-E1 \
  --after runs/after-E0 runs/after-E1
```

The implementation pairs each patient's predictions, averages differences across the two inference seeds, and resamples patients within each disease stratum. The default is 5,000 bootstrap samples with percentile limits at 2.5% and 97.5%. This interval describes patient sampling for a fixed pair of libraries. It does not estimate variation across learning runs.

### Simulated cost

```bash
python -m scripts.evaluation.clinical_cost runs/F3-L1-E0
```

This reads the audited events of a local run and prints aggregate request costs. It counts one initial visit and a new visit for an examination after an investigation. It merges overlapping panel components within one order, charges later repeat orders, and reports unmapped laboratory names as a count. It also reports a flat-visit variant and an upper contrast-price variant. See [price mapping](../scripts/evaluation/clinical_cost_prices.py), [CMS laboratory rates](https://www.cms.gov/files/zip/26clabq1.zip), [Bright Light imaging prices](https://www.brightlightimaging.com/assets/uploads/2026/01/2026SelfPay%20NEW.pdf), and [Houston Medical Imaging prices](https://shayahealth.com/resources/hmi_cash_price_list.pdf). These are simulated study costs.

## Configuration reference

| Phase | Qwen config | Gemma config |
|---|---|---|
| Training diagnosis | [learning](../configs/learning.toml) | [learning](../configs/gemma/learning.toml) |
| Student reflection | [F1](../configs/feedback-trajectory-only-64k.toml), [F2](../configs/feedback-score-only-64k.toml), [F3/F5](../configs/feedback-64k.toml), [F4](../configs/feedback-gold-guideline-64k.toml) | [feedback](../configs/gemma/feedback.toml) |
| Frozen evaluation | [diagnosis](../configs/diagnosis-32k-probe.toml) | [evaluation](../configs/gemma/evaluation.toml) |

The native runner uses a server capacity of 65,536 tokens during learning. The phase configs set separate budgets for diagnosis, reflection and frozen inference. The [teacher config](../configs/personalized-teacher-native.toml) uses low reasoning effort. The wrapper selects bounded-step configs and leaves optional replay and publication gates off. Historical cluster schedulers and private run directories are unnecessary for these commands.

The [DxEvolve adapter](../baselines/dxevolve/README.md) has a separate setup and uses the same locally reconstructed patient splits.
