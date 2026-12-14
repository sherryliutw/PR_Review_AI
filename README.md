# PR Review AI

An open-source LLM fine-tuned on real human code reviews from GitHub (10–15K Python samples filtered from a 355K-row dataset), shipped as a GitHub App that auto-reviews pull requests. The system is built end to end: raw HuggingFace dataset → QLoRA adapter → FastAPI webhook service → Docker image → Helm chart → GitHub Actions CI/CD. The parts that didn't work are documented too, because that's where most of the learning was.

The goal was to build and understand the whole pipeline, not to produce a state-of-the-art review model.

Current state: training and the API are verified end-to-end on a real PR (Colab T4). The Helm deployment is verified in dry-run mode on a local `kind` cluster, not yet on a GPU cluster. Training stopped at v2; v3 is designed but was not run.

An example from the v2 evaluation set, on a PR that hardcoded an API key in source:

> I would strongly advise against using a hardcoded API key... use environment variables or other secure storage mechanisms.

That isn't typical of every run: the same case passes on some runs and fails on others. See [Results](#results).

## How it works

Three layers, each independently deployable:

1. **Training** (Colab Pro, T4 GPU) — HF dataset → filter → QLoRA fine-tune → 65 MB adapter
2. **Backend** (FastAPI + PostgreSQL) — GitHub webhook → HMAC verify → fetch before/after code → model inference → post review comments → save history
3. **Deployment** (Docker + Helm + GitHub Actions) — multi-stage CUDA image, Bitnami PostgreSQL subchart, GPU resource requests, CI builds and pushes to GHCR

## Results

| Version | Training config | Eval score | Key finding |
|---|---|---|---|
| **v1** | 1 epoch, 10K samples, vanilla HF + PEFT + TRL | 1/3 on hand-picked tests | Identifies some patterns; misses security issues |
| **v2** | 2 epochs, 15K samples, **Unsloth** (~2× speedup) | ~3/10 on expanded 10-case set, unstable | Validation loss flat after epoch 1 — more epochs ≠ better |
| **v3** (not run) | 1 epoch, 15K positive-only samples | — | Hypothesis: removing `is_negative=True` (25% of data) would reduce "no issues found" bias |

Two things came out of the v2 evaluation. First, the model was biased toward saying "no issues found". The likely cause is that 25% of the training data was negative examples; v3 is set up in the training config to test that by dropping them. Second, some of the eval cases were unfair: SQL injection is 0.37% of the data and N+1 queries 0.01%, so the model was never really taught those patterns. The eval is now split into *fair* (well-represented) and *stretch* (under-represented) buckets so the score actually means something.

## Tech stack

| Layer | Tools |
|---|---|
| **Fine-tuning** | CodeLlama-7B-Instruct, QLoRA (4-bit), Unsloth, bitsandbytes, PEFT |
| **Training data** | [`ronantakizawa/github-codereview`](https://huggingface.co/datasets/ronantakizawa/github-codereview) (355K rows, filtered to Python + `quality_score ≥ 0.5`) |
| **Inference** | Transformers + PEFT (direct), CUDA 12.1 |
| **API** | FastAPI, httpx, PyJWT (GitHub App auth), pydantic-settings |
| **Database** | PostgreSQL, async SQLAlchemy + asyncpg |
| **Infra** | Docker (multi-stage), Helm (Bitnami PostgreSQL subchart), Kubernetes (`nvidia.com/gpu`) |
| **CI/CD** | GitHub Actions → GHCR → Helm deploy |
| **Dev tunnel** | smee.io (forwards GitHub webhooks to Colab) |

## Design decisions

- **QLoRA over full fine-tuning.** Trainable params are ~0.06% of total, it fits on a single T4 (16 GB VRAM), and the adapter is 65 MB instead of 14 GB.
- **`before_code` + `after_code` over raw diffs.** It gives the model full context, closer to how a human reviewer reads code. Diffs alone are too compressed.
- **Unsloth for v2.** ~2× training speedup and ~40–50% less VRAM with identical accuracy, and the adapters still load with vanilla `peft.PeftModel.from_pretrained`, so the API server doesn't need Unsloth at runtime.
- **Direct Transformers + PEFT inference, not vLLM.** For v1, simpler beats faster. vLLM/TGI is worth revisiting if latency under real traffic becomes the bottleneck.
- **Background-task webhook handling.** GitHub kills webhooks at 10s, so the handler responds immediately and runs the review pipeline async.
- **Dry-run mode (`SKIP_MODEL_LOAD=true`).** The full API stack runs on CPU/macOS with placeholder reviews, which made it possible to test the Helm deployment without a GPU cluster.

## Running it

Without a GPU, dry-run mode skips the model and returns placeholder reviews. Works on macOS and CPU-only machines, needs Python 3.11+:

```bash
git clone https://github.com/sherryliutw/PR_Review_AI.git
cd PR_Review_AI
python3 -m venv .venv && source .venv/bin/activate

# Enough for dry run; use `pip install -r api/requirements.txt` for real inference
pip install fastapi uvicorn "sqlalchemy[asyncio]" aiosqlite httpx PyJWT cryptography pydantic-settings

export SKIP_MODEL_LOAD=true
export GITHUB_APP_ID=1
export GITHUB_WEBHOOK_SECRET=dev-secret
export GITHUB_PRIVATE_KEY_PATH=/tmp/unused.pem
export DATABASE_URL=sqlite+aiosqlite:///./reviews.db

uvicorn api.main:app --port 8000
```

```bash
curl localhost:8000/health
# {"status":"healthy","model_loaded":false,"dry_run":true}
```

Those placeholder values are enough to start the server. Reviewing a real PR needs real GitHub App credentials.

To run the tests (no GPU, GitHub access or database server needed):

```bash
pip install pytest
pytest tests/
```

Running with the model needs Linux and an NVIDIA GPU, because 4-bit `bitsandbytes` requires CUDA. The notebooks run on Colab:

| Notebook | Purpose |
|---|---|
| [3_unsloth_fine_tuning.ipynb](3_unsloth_fine_tuning.ipynb) | Train the adapter (current, Unsloth) |
| [1_lora_fine_tuning.ipynb](1_lora_fine_tuning.ipynb) | Original v1 training notebook |
| [2_api.ipynb](2_api.ipynb) | Serve the API on a Colab GPU through a smee.io tunnel |

Adapter weights are not in this repo. Train your own, then point `ADAPTER_PATH` at the output.

<details>
<summary><strong>Deploy with Helm</strong></summary>

Build and push your own image, then:

```bash
helm dependency update helm/pr-review-ai
helm upgrade --install pr-review-ai helm/pr-review-ai \
  --namespace pr-review-ai --create-namespace \
  --set image.repository=<your-registry>/pr-review-ai \
  --set secrets.githubAppId=<app-id> \
  --set secrets.githubWebhookSecret=<webhook-secret> \
  --set-file secrets.githubPrivateKey=<path-to-key.pem> \
  --set postgresql.auth.password=<db-password> \
  --set adapter.enabled=true \
  --set adapter.existingClaim=<adapter-pvc>
```

The cluster needs the NVIDIA device plugin. Configuration is via environment variables or a gitignored `.env` file: `GITHUB_APP_ID`, `GITHUB_PRIVATE_KEY_PATH`, `GITHUB_WEBHOOK_SECRET` and `DATABASE_URL` are required; `ADAPTER_PATH` and `SKIP_MODEL_LOAD` are optional.

</details>

## Known limitations

- The `/reviews` endpoint has no authentication yet, so only `/webhook` should be exposed publicly. Review history, including before/after file contents, is stored with no automatic deletion, and logs should be treated as sensitive when reviewing private repos.
- Model quality is the main constraint: v2 scores about 3/10 and its output is unstable across runs. The next experiment would be v3, with each eval case run several times so the scores can be compared.

## License

MIT
