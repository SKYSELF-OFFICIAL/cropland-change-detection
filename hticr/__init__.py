"""Model definitions for bi-temporal RGB cropland change detection."""
from .registry import BASELINES, VARIANTS, build_model, verify_external

__all__ = ["BASELINES", "VARIANTS", "build_model", "verify_external"]
