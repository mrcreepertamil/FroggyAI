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

## Standalone operation — no Cloudflare Worker required

FroggyImage is independent of Cloudflare Workers. Its training and image
generation scripts run as ordinary Python programs on a computer with the
required PyTorch dependencies and suitable compute. They do not call the
FroggyAI Worker, Workers AI, or any hosted image-generation API.

Train and generate locally using the commands above. The model checkpoint and
output PNG stay on the machine where the scripts run unless you choose to copy
them elsewhere.

The FroggyAI website is a separate deployment concern: a static Cloudflare
Pages frontend cannot execute this Python model by itself. If you later want
website visitors to generate images, we can connect the page directly to a
separately hosted inference service or run the model locally for personal use.
Neither option requires putting image inference in a Cloudflare Worker.

The model has not yet been trained or deployed.
