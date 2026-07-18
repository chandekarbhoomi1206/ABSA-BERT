import json
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Some Windows CPU/Anaconda combinations crash inside oneDNN during
    # repeated LSTM backward passes. Native PyTorch kernels are slower but
    # stable and produce the same model outputs.
    if not torch.cuda.is_available() and hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.enabled = False
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
