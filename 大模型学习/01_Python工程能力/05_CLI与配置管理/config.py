from dataclasses import dataclass, asdict


@dataclass
class TrainConfig:
    model: str = "qwen-mini"
    lr: float = 1e-4
    batch_size: int = 8
    epoch: int = 3


def to_dict(cfg: TrainConfig):
    return asdict(cfg)
