"""Generate a 64x64 image from a prompt using a trained FroggyImage checkpoint."""
import argparse
import torch
from PIL import Image
from froggy_image import FroggyImage, encode_prompt

@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", required=True)
    p.add_argument("--checkpoint", default="image_model/checkpoints/froggy-image.pt")
    p.add_argument("--output", default="froggy-image.png")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(a.checkpoint, map_location=device, weights_only=True)
    model = FroggyImage(base=checkpoint.get("base", 64)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    torch.manual_seed(a.seed)
    tokens = encode_prompt(a.prompt).unsqueeze(0).to(device)
    betas = torch.linspace(1e-4, 0.02, checkpoint["timesteps"], device=device)
    alphas = 1 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    x = torch.randn(1, 3, 64, 64, device=device)
    for i in reversed(range(checkpoint["timesteps"])):
        t = torch.tensor([i], device=device)
        predicted_noise = model(x, t, tokens)
        x = (x - betas[i] / torch.sqrt(1 - alpha_bars[i]) * predicted_noise) / torch.sqrt(alphas[i])
        if i > 0: x += torch.sqrt(betas[i]) * torch.randn_like(x)
    pixels = ((x[0].clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels).save(a.output)
    print(f"Saved {a.output}")

if __name__ == "__main__": main()
