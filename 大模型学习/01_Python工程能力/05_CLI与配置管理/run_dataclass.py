import json
from datetime import datetime

from config import TrainConfig, to_dict


def main():
    cfg = TrainConfig(model="qwen2-7b", lr=2e-4, batch_size=4, epoch=5)
    payload = {"time": datetime.now().isoformat(), "config": to_dict(cfg)}
    print(payload)
    with open("result_dataclass.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
