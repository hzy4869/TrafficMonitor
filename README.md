# AdaUMon

**Adaptive UAV Monitoring with Trajectory-Temporal and Target-Relational Representation via Reinforcement Learning**

Zeyun Hu, Yuejiao Xie, Zhiheng Li, Maonan Wang, and Man-On Pun  
*2026 IEEE 20th International Conference on Control and Automation (ICCA)*

[IEEE Xplore](https://ieeexplore.ieee.org/document/11618185) · [DOI](https://doi.org/10.1109/ICCA69928.2026.11618185) · [BibTeX](#citation)

AdaUMon learns an adaptive UAV routing policy for dynamic monitoring requests using recent motion and relationships among outstanding targets, without a preloaded map of communication-restricted regions.

![Example UAV trajectory](drone_trajectory.jpg)

## Method

AdaUMon formulates sequential UAV monitoring as a Markov decision process.

| Component | Description |
| --- | --- |
| Trajectory-Temporal Encoder (TTE) | Encodes absolute positions and successive displacements with learnable upsampling. |
| Target-Relational Encoder (TRE) | Applies multi-head self-attention across targets and mean pooling for permutation-invariant representation. |
| PPO actor–critic | Uses the combined features to learn a policy and estimate state value. |

The reward combines progress toward targets, a per-step cost, and spatial penalties to encourage efficient routing and avoidance of restricted regions.

## Results reported in the paper

The study evaluates urban scenarios in Longgang, Shenzhen, and Manhattan, New York. The reported comparison with DRTSP shows a **43.1% reduction in flight distance** and a **42.2% reduction in average service time**. Removing TRE in the Manhattan ablation increased flight distance by **62.1%** relative to the full model. See the [paper](https://doi.org/10.1109/ICCA69928.2026.11618185) for experimental conditions.

| Environment | Evaluation | Traditional routing |
| :---: | :---: | :---: |
| ![Environment map](environment_map.png) | ![Evaluation output](Evaluate_Result.png) | ![Traditional route](Tradition_path.png) |

## Installation

Use a dedicated Python environment. The following commands assume a POSIX shell.

```bash
git clone https://github.com/hzy4869/TrafficMonitor.git
git clone https://github.com/Traffic-Alpha/TransSimHub.git
cd TrafficMonitor
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ../TransSimHub
python -m pip install -r requirements.txt
```

The [requirements](requirements.txt) pin Eclipse SUMO 1.24.0, PyTorch 2.9.0 and Stable-Baselines3 2.7.0. Ensure SUMO is on your PATH and set SUMO_HOME to the installation directory containing tools/. For example:

```bash
export SUMO_HOME=/usr/share/sumo
sumo --version
python -m pip check
```

## Training and evaluation

Run from the repository root. Inspect the scenario and policy implementation in [train_sigppo.py](train_sigppo.py) before training.

```bash
python train_sigppo.py --help
python train_sigppo.py --env_name LONG_GANG_modified --policy_model fusion --speed 160
```

The default run uses 10 parallel environments and 3 million timesteps. The scenario is loaded from sumo_envs/<env_name>/env/osm.sumocfg. Note that the current training script imports CustomModel from train_utils.baseline_models; the policy_model argument labels the output directory and does not itself select the feature extractor. Check the extractor implementation when reproducing the paper's variants.

Training creates logs/, models/, and tensorboard/ under the run directory. The default checkpoint directory is:

```text
Result/LONG_GANG_modified/speed_160/fusion/explore_500_n_steps_512_lr_0.0005_batch_size_32/models/
```

[Evaluation](eval_sigppo.py) requires both best_model.zip and best_vec_normalize.pkl from the same run.

```bash
python eval_sigppo.py --env_name LONG_GANG_modified --policy_model fusion --speed 160
```

Pass matching training arguments (including num_seconds, n_steps, lr and batch_size) to locate the correct checkpoints. Evaluation uses one environment and writes Evaluate_Result.png. Review the scenario-specific map image and plotting offsets before visualizing another map.

For matched comparisons, use the same map, initial UAV position, target arrivals and episode limit across policies. Record random seeds, checkpoints, simulation settings and dependency versions. Compare flight distance and service time alongside restricted-region violations.

## Code guide

| Task | Files |
| --- | --- |
| Simulation | [sumo_envs/](sumo_envs/), [env_utils/](env_utils/) |
| Observation construction | [observ.py](observ.py) |
| Training and evaluation | [train_sigppo.py](train_sigppo.py), [train_utils/](train_utils/), [eval_sigppo.py](eval_sigppo.py) |
| Algorithmic routing | [algorithmic_drone_control.py](algorithmic_drone_control.py), [dijkstra.py](dijkstra.py) |
| Assets | [asset/](asset/), [imgs/](imgs/) |

## Citation

If you use AdaUMon in your research, please cite:

```bibtex
@inproceedings{hu2026adaumon,
  author = {Hu, Zeyun and Xie, Yuejiao and Li, Zhiheng and Wang, Maonan and Pun, Man-On},
  title = {{AdaUMon}: Adaptive {UAV} Monitoring with Trajectory-Temporal and Target-Relational Representation via Reinforcement Learning},
  booktitle = {2026 IEEE 20th International Conference on Control and Automation (ICCA)},
  year = {2026},
  pages = {405--410},
  doi = {10.1109/ICCA69928.2026.11618185}
}
```

## License and acknowledgments

See the [MIT License](LICENSE). The simulation workflow builds on [TransSimHub](https://github.com/Traffic-Alpha/TransSimHub) and [Eclipse SUMO](https://sumo.dlr.de/).
