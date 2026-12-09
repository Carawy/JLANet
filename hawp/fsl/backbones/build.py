from .registry import MODELS
from .heads import MultitaskHead
from .jlanet import PointLineNet


@MODELS.register("PointLine")
def build_point_line(cfg, **kwargs):
    head_size = cfg.MODEL.HEAD_SIZE
    out_feature_channels = cfg.MODEL.OUT_FEATURE_CHANNELS
    model = PointLineNet(
        head=lambda c_in, c_out: MultitaskHead(c_in, c_out, head_size=head_size),
        cfg=cfg)

    model.out_feature_channels = out_feature_channels

    return model


def build_backbone(cfg, **kwargs):
    assert cfg.MODEL.NAME in MODELS,  \
        "cfg.MODEL.NAME: {} is not registered in registry".format(cfg.MODEL.NAME)

    return MODELS[cfg.MODEL.NAME](cfg, **kwargs)
