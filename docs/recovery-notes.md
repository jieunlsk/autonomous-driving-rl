# Recovery and Reproducibility Notes

## Provenance

This repository archives my undergraduate engineering research conducted at King's College London in 2024, showcasing the original implementation, experimental results and explainable AI interface designs.

- `src/train_rl.py`: Recovered from the dissertation appendix (PDF pages 52–55). Formatting and indentation have been restored, and machine-specific paths have been replaced with configurable environment variables.
- `results/`: Original experimental results for PPO, SAC and TD3, including the SAC hyperparameter study and simulation environment.
- `design/`: Original user-centric interface designs exploring AI transparency and explainability.
- `docs/code-excerpts/`: Implementation excerpts covering autoencoder architecture, data preprocessing, model training and reward function design.

## Project Availability and Reproducibility

1. The repository preserves the core training implementation and original research findings. Full replication requires the original autoencoder package, trained model checkpoints, datasets, supporting scripts and a compatible DonkeyCar simulation environment.
2. The explainable AI component explores LLM-based explanations through user-centric interface designs rather than an implemented LLM inference system.
3. The recovered implementation has not been rerun.

## Future Development

- Update the implementation for current Gymnasium and Stable-Baselines3 versions.
- Validate observation processing, autoencoder compatibility, feature extraction and replay-buffer compression.
- Introduce independent evaluation environments and reproducible experiment configurations.
- Extend the evaluation to more diverse driving environments.
- Integrate LLM-based explanations into the autonomous driving interface.

## Configuration

The archived implementation uses the following environment variables:

- `AAE_SOURCE_PATH`: Directory containing the autoencoder package.
- `AE_PATH`: Path to the trained autoencoder checkpoint.
- `DONKEY_OUTPUT_PATH`: Directory for model outputs and training logs (defaults to `outputs`).

These configuration settings provide a starting point for restoring the original experimental environment.
