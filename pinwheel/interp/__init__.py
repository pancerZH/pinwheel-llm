"""Interpretability tools shared by the scripts in scripts/ (stage 11 on).

  hooks    read, set or add to activations at a site (resid, z, neurons) inside a `with` block; mean head outputs for
           mean-ablation; steering; path patching through attention (Paths) and attention weights
  common   load a checkpoint, encode same-length prompts, AUROC, Cohen's d, a cluster bootstrap
  fisher   per-task Fisher / Taylor sensitivities and the capacity maps' pruning checks
  othello, mines, tiles, cube   each game's prompt layout, labels and two-step answer probabilities

The methods reproduced from papers, each with its own tests, stay in their modules: pinwheel.patching (activation
patching through nnsight), pinwheel.neurons (task-specific neurons), pinwheel.probe (linear probes) and
pinwheel.crosscoder.
"""
