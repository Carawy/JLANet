"""Line segment evaluation utilities."""

__all__ = ["LSDEvaluator"]


def __getattr__(name):
    if name == "LSDEvaluator":
        from .evaluation import LSDEvaluator
        return LSDEvaluator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
