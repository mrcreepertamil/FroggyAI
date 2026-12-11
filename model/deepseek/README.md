# FroggyAI — self-hosted DeepSeek chatbot

This folder adds the actual published **DeepSeek-R1-Distill-Qwen-1.5B** model
as an optional, independently hosted chatbot backend. It loads the official
model weights directly; it does not call the DeepSeek API.

- Model: [deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
- Model card: MIT licence; this checkpoint is derived from Qwen 2.5, whose
  upstream licence is Apache 2.0. Keep both licence notices with redistributed
  model files and follow the model card's terms.
- Runtime: PyTorch + Hugging Face Transformers.
- The weights are downloaded at first startup and cached by Hugging Face. They
  are not committed to this Git repository.

## Hardware note

This is a roughly 1.5-billion-parameter checkpoint. It is much smaller than
the full DeepSeek-R1 model, but it is still not a good fit for FroggyAI's
existing free Render CPU service. CPU inference may be very slow and memory
requirements depend on dtype, context length, and concurrent requests.
Use a machine with sufficient RAM or a GPU for a usable deployment. The
existing FCT service and checkpoint are deliberately unchanged.

## Install

Use a fresh Python 3.10+ environment on the machine that will host this model:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r model/deepseek/requirements.txt
```

On Windows, activate the environment with `.venv\\Scripts\\activate`.

## Start the service

Set a private service token, then start the separate service from the repository
root:

```bash
export DEEPSEEK_SERVICE_TOKEN="choose-a-long-private-token"
uvicorn serve:app --app-dir model/deepseek --host 0.0.0.0 --port 8000
```

The first startup downloads the official model weights. Set the following
environment variables when needed:

| Variable | Default | Purpose |
|---|---|---|
| `DEEPSEEK_MODEL_ID` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | Hugging Face model ID |
| `DEEPSEEK_SERVICE_TOKEN` | none | Required Bearer token |
| `DEEPSEEK_DEVICE_MAP` | `auto` | Transformers device placement |
| `DEEPSEEK_MAX_INPUT_TOKENS` | `4096` | Maximum prompt tokens |

## API compatibility

The service exposes:

- `GET /health`
- `POST /generate` with `{"messages":[{"role":"user","content":"Hello"}]}`

The request and response shape is compatible with FroggyAI's existing
Worker-to-inference pattern. Configure the Worker to call this service only
when a suitable host is ready. Do not put the service token in frontend code.

## Safety and rollout

- This backend is separate; it does not replace FCT or alter the production
  checkpoint.
- Do not point the live Worker at this service until it has been deployed,
  authenticated, and tested.
- Run a small private test set and check latency, memory use, and output quality
  before switching FroggyAI's default chatbot.
- DeepSeek-R1 can generate explicit reasoning tags. The endpoint returns the
  final answer section to the UI rather than the tagged reasoning section.

## Licence notices

The DeepSeek model card identifies the R1 distill weights as MIT-licensed and
notes their Qwen 2.5 lineage. Refer to the upstream model card and retain the
applicable DeepSeek MIT and Qwen Apache 2.0 notices when redistributing.
