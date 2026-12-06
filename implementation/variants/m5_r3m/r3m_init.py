"""Load the existing official R3M convnet without constructing unrelated R3M heads."""
from pathlib import Path
import torch
from torch import nn

def initialize_r3m(backbone, filename):
    filename = Path(filename)
    if not filename.is_file():
        raise FileNotFoundError(f"Required pretrained R3M checkpoint not found: {filename}")
    payload = torch.load(filename, map_location="cpu", weights_only=True)
    payload = payload.get("r3m", payload)
    state = {key.split("convnet.", 1)[1]: value for key, value in payload.items()
             if key.startswith(("convnet.", "module.convnet."))}
    if not state:
        raise ValueError("Checkpoint contains no official R3M convnet weights")
    # Strict loading also checks all convolution/BatchNorm tensor shapes and keys.
    backbone.load_state_dict(state, strict=True)
    return {
        "source": str(filename), "source_format": "official R3M convnet state dictionary",
        "strict": True,
        "convolution_tensors": [name + ".weight" for name, module in backbone.named_modules()
                                if isinstance(module, nn.Conv2d)],
        "batchnorm_affine_discarded_by_official_gn_conversion":
            [name + "." + suffix for name, module in backbone.named_modules()
             if isinstance(module, nn.BatchNorm2d) for suffix in ("weight", "bias")],
        "batchnorm_running_buffers_discarded":
            [name + "." + suffix for name, module in backbone.named_modules()
             if isinstance(module, nn.BatchNorm2d)
             for suffix in ("running_mean", "running_var", "num_batches_tracked")],
        "groupnorm_initialization": "Original DP replacement: weight=1, bias=0; BN affine is not copied",
    }
