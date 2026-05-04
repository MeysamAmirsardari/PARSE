"""
SORN — Self-Organizing Recurrent Neural Network
=================================================

A modular Python implementation of Lazar, Pipa & Triesch (2009).

Quick start::

    from sorn import SORN, SornParams, CountingTask, Experiment, ExperimentConfig

    params = SornParams(N_E=200, seed=42)
    config = ExperimentConfig(plasticity_steps=50_000)

    exp = Experiment(
        task_cls=CountingTask,
        task_kwargs={"n": 8},
        sorn_params=params,
        config=config,
    )
    result = exp.run()
"""

from .config import SornParams, STDParams, ExperimentConfig
from model import SORN
from .tasks import BaseTask, CountingTask
from .readout import LinearReadout
from .monitor import PopulationMonitor, Snapshot
from .experiment import Experiment, ExperimentResult
from .plotting import plot_network_analysis, plot_scaling_comparison, unique_path

__all__ = [
    # Config
    "SornParams",
    "STDParams",
    "ExperimentConfig",
    # Model
    "SORN",
    # Tasks
    "BaseTask",
    "CountingTask",
    # Readout
    "LinearReadout",
    # Observability
    "PopulationMonitor",
    "Snapshot",
    # Experiment
    "Experiment",
    "ExperimentResult",
    # Plotting
    "plot_network_analysis",
    "plot_scaling_comparison",
    "unique_path",
]