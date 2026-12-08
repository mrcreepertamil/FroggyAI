# FCT inference service

This service runs the locally trained **FCT 1.0 (Froggy Conversation Transformer)** checkpoint. The API reports both the inference software release and the checkpoint's training version.
It does not call Llama, Workers AI, or a third-party model API.

## Requirements

- Python 3.10+
- PyTorch 2.2+
- A trained checkpoint supplied at runtime

No checkpoint or training dataset is included in Git.

## Run locally

From the repository root:

```bash
pip install -r model/serve-requirements.txt
PYTHONPATH=model FCT_CHECKPOINT=model/checkpoints/fct-chat.pt FCT_API_TOKEN=replace-with-a-long-random-secret uvicorn serve:app --app-dir model --host 0.0.0.0 --port 8000
```

Check `http://localhost:8000/health` for `release_version`, `model_version`, and checkpoint status. New checkpoints created by FCT 1.0 training scripts record version `1.0.0`; older checkpoints are marked as legacy. The `/generate` endpoint requires
`Authorization: Bearer <FCT_API_TOKEN>`.

## Deploy on Render

The Render service uses a private Secret File so the checkpoint does not need to be committed to the public Git repository.

1. Create a Base64 text copy of the checkpoint on your computer:

   ```bash
   python -c "import base64; from pathlib import Path; Path('fct-chat.pt.b64').write_text(base64.b64encode(Path('fct-chat.pt').read_bytes()).decode('ascii'))"
   ```

2. Open the Render service and select **Environment**.
3. Under **Secret Files**, add a file named `fct-chat.pt.b64`.
4. Paste the complete contents of the generated `fct-chat.pt.b64` file, then save.
5. Confirm the service environment variable `FCT_CHECKPOINT` is set to `/etc/secrets/fct-chat.pt.b64`.

The server decodes the Base64 text in memory and loads the original PyTorch checkpoint. The Base64 copy is under 1 MB for the current starter checkpoint, within Render's documented combined Secret Files size limit.

The Render service also needs `FCT_API_TOKEN` set as an environment variable. Keep its value private; it must match the Cloudflare Worker secret of the same name.

## Docker

Build from the repository root:

```bash
docker build -f model/Dockerfile -t froggy-fct .
```

The checkpoint must exist at `model/checkpoints/fct-chat.pt` before building because it
is copied into the image. Keep the image private: it contains the trained model weights.

## Connect FroggyAI on Cloudflare

Configure these Worker variables/secrets:

- `FCT_API_URL`: the base URL of the inference service, for example
  `https://your-private-fct-host.example`
- `FCT_API_TOKEN`: a secret matching the token on the inference service

FroggyAI's `/api/chat` route calls this FCT service. It does not fall back to Llama
or Workers AI if FCT is unavailable. Without the trained checkpoint, a reachable host,
and matching token settings, chat returns a configuration error.

## Current limitations

FCT 1.0 is the first versioned model-engine release, not a claim of production-grade language ability. The starter model has a short context window (128 bytes by default) and is not a capable
general-purpose assistant yet. Training data and a checkpoint are still required. Search
can be attempted through the existing optional Brave integration, but FCT must learn the
`SEARCH: query` convention for that workflow to work reliably.

File analysis is temporarily disabled in the Worker because the current FCT context window
cannot safely or reliably process uploaded files. It should be re-enabled only after the
model's context handling and evaluation are improved.
