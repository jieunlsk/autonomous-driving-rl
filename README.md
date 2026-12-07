# Autonomous Driving with Deep Reinforcement Learning

**Jieun Lee · King's College London · BEng Engineering research project (2024)**

An experimental autonomous driving system combining deep reinforcement learning, computer vision and autoencoder-based feature extraction. The project compares three continuous-control algorithms in the DonkeyCar simulator and explores how explainable AI could make autonomous driving decisions more understandable to users.

> **Project status:** Archived undergraduate research project (2024), showcasing the original implementation, experimental results and explainable AI interface designs.

## Problem and approach

The aim was to develop a driving agent that learns steering and throttle control while balancing progress, stability and track adherence, then explore ways to communicate AI decisions to non-technical users.

![DonkeyCar simulator](results/simulator.png)

The experimental pipeline:

```mermaid
flowchart LR
    A[DonkeyCar camera input] --> B[Augmented autoencoder]
    B --> C[Custom CNN feature extractor]
    C --> D[PPO / SAC / TD3 policy]
    D --> E[Steering and throttle]
    E --> A
```

- **Representation learning:** trained an augmented autoencoder (AAE) for 200 epochs with a 32-dimensional latent space and image augmentation.
- **Policy learning:** compared Proximal Policy Optimisation (PPO), Soft Actor-Critic (SAC) and Twin Delayed DDPG (TD3) using Stable-Baselines3.
- **Optimisation:** designed reward shaping and investigated discount factors and policy network sizes.
- **Evaluation:** monitored mean episode reward and episode length with evaluation callbacks and TensorBoard. The report describes one million training timesteps per algorithm.

## Experimental results

SAC was selected in the original report for its higher peak reward (above 10,000) and longer episodes (approximately 7,000 steps), despite greater variability. TD3 showed more stable learning, while PPO learned quickly but plateaued earlier. These are descriptive findings for the reported simulator experiments, not evidence of road safety or generalisation.

### PPO
![Original PPO evaluation plots](results/ppo.png)

### SAC
![Original SAC evaluation plots](results/sac.png)

### TD3
![Original TD3 evaluation plots](results/td3.png)

### SAC hyperparameter study
![Original discount-factor and network-size comparisons](results/sac-ablation.png)

The dissertation compared discount factors of 0.98, 0.99 and 0.995 and network configurations of [64, 64], [256, 256] and [512, 512]. It favoured 0.99 for consistent improvement in episode length and observed diminishing returns between the larger network sizes.

## Explainable AI and user experience

The second part of the project explored how an interface could communicate autonomous vehicle observations and decisions to passengers and other stakeholders. The proposed design combines a vehicle dashboard, map, event explanations and user questions. LLM-based explanations were researched as a possible future integration; they were **not implemented** in the recovered training pipeline.

![Original interface design concept](design/interface-concept.png)

## Repository structure

```text
src/train_rl.py          Recovered appendix training script
results/                 Original simulator and evaluation figures
design/                  Original UX/UI concept
docs/code-excerpts/      Original implementation screenshots
docs/recovery-notes.md    Provenance, missing assets and known issues
requirements.txt         Unpinned dependency inventory
```

## Technologies

Python, PyTorch, NumPy, Stable-Baselines3, OpenAI Gym, DonkeyCar and TensorBoard.

## Reproduction status

The training script depends on a compatible simulator, an external autoencoder module and its trained checkpoint. These are not included, and the original working directory, training data and exact dependency versions are unavailable. The figures are from the original experiments, not a new run. Historical Gym and Stable-Baselines3 compatibility also needs verification. See [recovery notes](docs/recovery-notes.md) for the specific blockers and original settings. No new training or runtime verification is claimed.

## Attribution

Based on the final project report *Self-driving with Reinforcement Learning* (25 July 2024), King's College London. The RL algorithms and simulator use existing third-party libraries; their respective licences and attribution requirements apply. The original full dissertation is not included in this repository.
