# FroggyAI 🐸

FroggyAI is a web-based AI chat and coding assistant.

## Live website

The Cloudflare Worker deployment is intended to be available at:

https://froggyai.pages.dev

## Cloudflare architecture

- **Cloudflare Pages** hosts the website frontend at https://froggyai.pages.dev.
- **Cloudflare Workers** runs the AI and memory API behind the Pages Function proxy.
- **Workers AI** runs the chat model `@cf/meta/llama-3.3-70b-instruct-fp8-fast`.
- **D1** stores saved memories in the `memories` table.
- **APP_PASSWORD** is a Worker secret that protects chat and memory endpoints.

The D1 database is named `froggyai-memory`. The database is created in the APAC region.

## First-time setup

The site remains locked until an owner sets the `APP_PASSWORD` Worker secret:

1. Open Cloudflare Dashboard.
2. Go to **Workers & Pages** and select **froggyai**.
3. Open **Settings → Variables and Secrets**.
4. Add a secret named `APP_PASSWORD` with a strong private password.
5. Save and reload the website.

Do not put the password in GitHub or share it publicly.

## Features

- General chat and programming help
- Saved memories stored persistently in D1
- Memories are included in future AI prompts
- Add, view, and delete memories
- Password-protected chat and memory APIs

Only notes explicitly saved in the Memory Store are persisted. Chat transcripts are not automatically saved.

## Local Python prototype

The original Flask prototype remains in `app.py`. To run it locally, install dependencies from `requirements.txt`, copy `.env.example` to `.env`, configure a compatible AI provider, and run `python app.py`.

## Costs and privacy

Workers AI usage may incur charges depending on the Cloudflare plan and current pricing. Review Cloudflare's Workers AI pricing before regular use.

The deployed app is designed as a single-owner personal tool with one shared password. It is not yet a multi-user product with separate accounts or per-user memory isolation.


## FroggyGPT: training an original model

The `model/` folder contains FroggyAI's first from-scratch language-model
experiment: a small byte-level Transformer implemented in PyTorch. It starts
with random weights and does not use a pretrained Llama or GPT model.

See [model/README.md](model/README.md) for setup, dataset preparation, training,
and text generation instructions. This is a small educational prototype, not
yet the model serving the live website. The current website continues to use
the configured Cloudflare Workers AI model until a separate inference host is
connected.


## FroggyImage: training an original image model

The `image_model/` folder contains a small text-conditioned diffusion-model
prototype with a compact U-Net, byte-level prompt encoding, and training and
generation scripts. It starts from random weights and does not use a pretrained
image model or image-generation API.

See [image_model/README.md](image_model/README.md) for dataset preparation,
training, and generation instructions. This is an experimental 64x64 prototype,
not a trained general-purpose image generator and not connected to the live
website. Training requires suitable compute outside a standard Cloudflare
Worker; deployment and website integration are future steps.
