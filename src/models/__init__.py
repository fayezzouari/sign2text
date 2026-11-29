from .lstm import SignCNN1D, SignLSTM
from .transformer import SignTransformer

MODELS = {"transformer": SignTransformer, "lstm": SignLSTM, "cnn1d": SignCNN1D}


def build_model(model_cfg: dict, in_dim: int, num_classes: int):
    cfg = dict(model_cfg)
    name = cfg.pop("name", "transformer")
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {list(MODELS)}")
    return MODELS[name](in_dim=in_dim, num_classes=num_classes, **cfg)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
