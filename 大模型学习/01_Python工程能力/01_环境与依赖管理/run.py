import json
import sys
import transformers
import datasets
import torch

report = {
    "python": sys.version,
    "transformers": transformers.__version__,
    "datasets": datasets.__version__,
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
}

with open("result.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print(report)