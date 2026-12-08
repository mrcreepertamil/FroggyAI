# FroggyImage 🐸

FroggyImage is an experimental text-conditioned image model built from a new,
random initialization. It does not load pretrained image-model weights or call
an image-generation API.

## Current prototype

- Small conditional diffusion model (DDPM-style noise prediction).
- Original compact U-Net implementation in froggy_image.py.
- Byte-level UTF-8 prompt encoding.
- 64x64 RGB training images with optional sidecar captions.
- Training and sampling scripts in PyTorch.

This is a research/learning prototype, not a capable general-purpose image
generator yet. Photorealism and artistic styles are goals, not achieved
capabilities. The initial model will need a large, well-captioned, properly
licensed dataset, substantial GPU training, evaluation and architecture
improvements before it can produce useful results.

## Install

From the repository root:

    python -m venv .venv
    pip install -r image_model/requirements.txt

## Prepare a dataset

Add images and optional same-name caption files under image_model/data/.
See data/README.md. Start with a small permitted dataset to verify the pipeline.

## Train from scratch

    python image_model/train.py --data image_model/data --steps 5000

The model parameters start randomly. A checkpoint is written to
image_model/checkpoints/froggy-image.pt.

## Generate

After a checkpoint exists:

    python image_model/generate.py --prompt "A green frog beside a pond, storybook illustration"

The starter sampler outputs a 64x64 PNG. It is intentionally small and slow;
this is not a production image pipeline.

## Model limitations and next milestones

1. Verify the training and sampling loop on a small dataset.
2. Add proper train/validation splits, checkpoint resume, and sample grids.
3. Improve text conditioning and add classifier-free guidance.
4. Scale resolution and model capacity only when suitable GPU compute is available.
5. Evaluate photorealistic and artistic prompts separately.
6. Profile inference and choose a supported deployment target.

## Hosting

Training this PyTorch model requires compute outside a standard Cloudflare
Worker. Cloudflare can host the FroggyAI website, API coordination and generated
image storage, but this starter checkpoint cannot simply be run inside a Worker.
The model is not connected to the live website and has not been trained or
deployed.
