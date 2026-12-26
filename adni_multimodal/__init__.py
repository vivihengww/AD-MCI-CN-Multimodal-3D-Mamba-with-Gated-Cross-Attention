"""No datasets, pretrained weights or network downloads are bundled."""
__all__ = ["MultiModalityADNIModel"]


def __getattr__(name):
    if name == "MultiModalityADNIModel":
        from .model import MultiModalityADNIModel
        return MultiModalityADNIModel
    raise AttributeError(name)

