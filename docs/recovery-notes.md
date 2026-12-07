# Recovery and reproducibility notes

## Provenance

- `src/train_rl.py`: appendix, PDF pages 52–55 (printed pages 46–49). PDF line wraps and indentation repaired. Two machine-specific paths were replaced with environment variables; algorithm settings were retained. Python syntax parsed successfully, but the script was not executed.
- `results/ppo.png`, `sac.png`: PDF page 37; `td3.png`: page 38; `sac-ablation.png`: page 40. Original figures, cropped without modifying plotted data.
- `results/simulator.png`: PDF page 26. `design/interface-concept.png`: PDF page 41, Figure 5.
- `docs/code-excerpts/`: original embedded screenshots from implementation chapter, PDF pages 25–36. These preserve the autoencoder, preprocessing, training and reward-function excerpts without representing them as complete runnable files.

## Missing or unresolved

1. Original autoencoder package (`ae.autoencoder.Autoencoder`), complete training and data collection scripts, environment registration/custom reward source, simulator binary and configuration, checkpoints, datasets and raw TensorBoard logs are not available in the recovered archive.
2. The appendix sets `total_timesteps` to 1,000, while the methodology reports 1,000,000. The archived script intentionally keeps 1,000 rather than silently replacing it. Its evaluation interval is 10,000, so this configuration is not sufficient to reproduce the reported evaluation curves.
3. The appendix relies on the external `Autoencoder.load()` method and a fixed feature dimension (`640 * 8`). The shape and checkpoint compatibility have not been verified.
4. Replay-buffer compression, observation axis order and model input shape require validation. Evaluation uses the training environment in the appendix; a separate evaluation environment would be preferable for a fresh experiment.
5. The report contains some inconsistent episode-length descriptions; README uses the comparative analysis in section 6.1.3 rather than claiming exact values or statistical significance.
6. Dependency versions and original seeds are unavailable. Gym, Gymnasium and Stable-Baselines3 APIs have changed across releases; no tested environment is supplied.
7. No original LLM inference code is present. The XAI interface is a proposed design, not a working explanation engine.

## If restoring the experiment later

Recover or recreate the external AAE package and simulator, train or recover the autoencoder checkpoint, establish compatible dependency versions, and validate observation shape, replay buffer, rewards and evaluation setup. The archive uses `AAE_SOURCE_PATH` (directory containing the `ae` package), `AE_PATH` (trained autoencoder checkpoint) and optional `DONKEY_OUTPUT_PATH` (defaults to `outputs`). These are configuration notes, not verified installation instructions.

Before publication, confirm permission to share academic work and any third-party code or visual assets. Do not add an open-source licence to code you do not have rights to license.
