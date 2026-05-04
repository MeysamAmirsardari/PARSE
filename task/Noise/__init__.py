"""
task.repeated_noise — Roving Noise Paradigm for SORN.
======================================================

Implements the repeated-noise implicit-memory experiment from:

    - Agus, Thorpe & Pressnitzer (2010), Neuron 66:610–618
    - Lu, Fishbein et al. — J. Neurosci. (songbird NCM)
    - Goto & Kitajo (2024), PLoS Comput. Biol. 20:e1012378

Modules
-------
noise_stimulus
    Stimulus generation (Novel vs. Repeated noise patterns).
noise_task
    Experiment runner (exposure + probe phases).
analyze_noise_memory
    Publication-quality analyses and plotting.
"""
