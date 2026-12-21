__version__ = "0.1.6"
__all__ = ["OmniEVIEMLX", "QueryGate", "maxsim"]


def __getattr__(name):
    # Lazy, so `python -m omnievie_mlx.convert` runs convert once, as __main__.
    if name in ("OmniEVIEMLX", "maxsim"):
        from . import encode

        value = getattr(encode, name)
    elif name == "QueryGate":
        from .gate import QueryGate as value
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted([*globals(), *__all__])
