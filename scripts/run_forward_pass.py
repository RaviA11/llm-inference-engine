"""A repeatable demonstration. No downloads or pretrained parameters."""
import argparse

import torch

from engine import Decoder, ModelConfig


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--trace", action="store_true", help="print intermediate shapes")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS unavailable. Try --device cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Try --device cpu")

    torch.manual_seed(336)
    model = Decoder(ModelConfig()).eval().to(args.device)
    ids = torch.tensor([[1, 7, 9, 3], [1, 7, 5, 2]], device=args.device)
    print("Device:", args.device)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    print("Input IDs:", ids.tolist())
    hooks = []
    if args.trace:
        for name, layer in model.named_modules():
            if name:
                hooks.append(layer.register_forward_hook(
                    lambda module, inputs, output, label=name: print(label, tuple(output.shape))
                ))
    logits = model(ids)
    for hook in hooks:
        hook.remove()
    print("Logits:", tuple(logits.shape))
    if not torch.isfinite(logits).all():
        raise RuntimeError("nonfinite logits")
    torch.testing.assert_close(logits[0, :2], logits[1, :2], atol=1e-5, rtol=1e-4)
    print("Shared prefix check passed.")
    print("Random-weight next-token guesses:", logits[:, -1].argmax(-1).tolist())


if __name__ == "__main__":
    main()
