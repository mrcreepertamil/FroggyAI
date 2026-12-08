"""Train FroggyImage from random initialization on captioned image files."""
import argparse
from pathlib import Path
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from froggy_image import FroggyImage, encode_prompt

class CaptionedImages(Dataset):
    def __init__(self, root, size=64):
        self.files = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
        if not self.files:
            raise SystemExit(f"No images found under {root}")
        self.transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)])
    def __len__(self): return len(self.files)
    def __getitem__(self, index):
        path = self.files[index]
        caption_file = path.with_suffix(".txt")
        caption = caption_file.read_text(encoding="utf-8").strip() if caption_file.exists() else path.stem.replace("_", " ")
        return self.transform(Image.open(path).convert("RGB")), encode_prompt(caption)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="image_model/data")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--timesteps", type=int, default=500)
    p.add_argument("--device", default="auto")
    p.add_argument("--checkpoint", default="image_model/checkpoints/froggy-image.pt")
    a = p.parse_args()
    device = "cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device)
    dataset = CaptionedImages(a.data)
    loader = DataLoader(dataset, batch_size=a.batch_size, shuffle=True, drop_last=len(dataset) >= a.batch_size)
    model = FroggyImage().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr)
    betas = torch.linspace(1e-4, 0.02, a.timesteps, device=device)
    alphas = 1 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    model.train()
    step = 0
    while step < a.steps:
        for images, tokens in loader:
            images, tokens = images.to(device), tokens.to(device)
            t = torch.randint(0, a.timesteps, (images.size(0),), device=device)
            noise = torch.randn_like(images)
            ab = alpha_bars[t].view(-1, 1, 1, 1)
            noisy = ab.sqrt() * images + (1 - ab).sqrt() * noise
            loss = F.mse_loss(model(noisy, t, tokens), noise)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % 100 == 0: print(f"step {step}/{a.steps} loss={loss.item():.4f}")
            if step >= a.steps: break
    output = Path(a.checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "timesteps": a.timesteps, "base": 64}, output)
    print(f"Saved random-init trained checkpoint: {output}")

if __name__ == "__main__": main()
