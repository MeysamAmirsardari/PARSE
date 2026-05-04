"""
model — Neural network architectures for auditory cortex simulation.
=====================================================================

Provides:
    - SORN_Classic: Original single-area SORN (Lazar et al., 2009)
    - AuditoryCortex: Hierarchical two-area model (A1 + PEG)
    - CorticalArea: Single cortical area with SORN dynamics
    - TonotopicInput: Frequency-organised thalamocortical input layer
"""

from .auditory_cortex import AuditoryCortex, CorticalArea, TonotopicInput
from .hierarchical_config import (
    HierarchicalConfig,
    AreaParams,
    get_preset,
    PRESETS,
)

__all__ = [
    "AuditoryCortex",
    "CorticalArea",
    "TonotopicInput",
    "HierarchicalConfig",
    "AreaParams",
    "get_preset",
    "PRESETS",
]
