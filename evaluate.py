
import sys
print(sys.executable)

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from benchmarl.algorithms import MappoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig

from freeze import FreezeBalanceTask


# Map each model to its folder and observation settings
MODELS = {
    "baseline": {
        "folder": Path("evaluation_results/baseline"),
        "label": "Baseline (Clean, No Teammate Obs)",
        "use_teammate_obs": False,
        "oracle_freeze_flag": False,
    },
    "freeze": {
        "folder": Path("evaluation_results/freeze"),
        "label": "Freeze-Trained (No Teammate Obs)",
        "use_teammate_obs": False,
        "oracle_freeze_flag": False,
    },
    "baseline_teammate_obs": {
        "folder": Path("evaluation_results/baseline_teammate_obs"),
        "label": "Clean + Anonymous Teammate Obs",
        "use_teammate_obs": True,
        "oracle_freeze_flag": False,
    },
    "freeze_teammate_obs": {
        "folder": Path("evaluation_results/freeze_teammate_obs"),
        "label": "Freeze-Trained + Anonymous Teammate Obs (Stage 4)",
        "use_teammate_obs": True,
        "oracle_freeze_flag": False,
    },
    "freeze_oracle_obs": {
        "folder": Path("evaluation_results/freeze_oracle_obs"),
        "label": "Freeze-Trained + Oracle Flag (Upper Bound)",
        "use_teammate_obs": True,
        "oracle_freeze_flag": True,
    },
}


# Evaluation conditions
FREEZE_PROBABILITIES = [0.00, 0.05, 0.10, 0.20, 0.30]
FREEZE_DURATION = 15

CONDITIONS = {
    "no_freezes": {
        "probability": 0.00,
        "duration": 0,
    }
}

for probability in FREEZE_PROBABILITIES[1:]:
    p_label = f"{probability:.2f}".replace(".", "")
    condition_name = f"freeze_p{p_label}_k{FREEZE_DURATION}"

    CONDITIONS[condition_name] = {
        "probability": probability,
        "duration": FREEZE_DURATION,
    }


def find_checkpoint(base_folder: Path) -> Path:
    matches = sorted(base_folder.rglob("checkpoint_2400000.pt"))

    if not matches:
        raise FileNotFoundError(
            f"No checkpoint_2400000.pt found under {base_folder}"
        )

    return matches[-1]


def create_task(
    freeze_probability: float,
    freeze_duration: int,
    use_teammate_obs: bool,
    oracle_freeze_flag: bool,
):
    original_task = VmasTask.BALANCE.get_from_yaml()

    task = FreezeBalanceTask(
        name="BALANCE",
        config=original_task.config.copy(),
    )

    task.config["n_agents"] = 4
    task.config["freeze_probability"] = freeze_probability
    task.config["freeze_duration"] = freeze_duration
    task.config["use_teammate_obs"] = use_teammate_obs
    task.config["oracle_freeze_flag"] = oracle_freeze_flag

    return task


def evaluate_checkpoint(
    checkpoint: Path,
    policy_name: str,
    model_cfg: dict,
    freeze_probability: float,
    freeze_duration: int,
    condition_name: str,
):
    print(f"Evaluating: {policy_name} | {condition_name}")

    task = create_task(
        freeze_probability=freeze_probability,
        freeze_duration=freeze_duration,
        use_teammate_obs=model_cfg["use_teammate_obs"],
        oracle_freeze_flag=model_cfg["oracle_freeze_flag"],
    )

    algorithm_config = MappoConfig.get_from_yaml()
    model_config = MlpConfig.get_from_yaml()
    critic_model_config = MlpConfig.get_from_yaml()

    config = ExperimentConfig.get_from_yaml()
    config.share_policy_params = True
    config.sampling_device = "cpu"
    config.train_device = "cpu"

    config.on_policy_collected_frames_per_batch = 6000
    config.on_policy_n_envs_per_worker = 10
    config.on_policy_minibatch_size = 400
    config.on_policy_n_minibatch_iters = 10
    config.max_n_iters = 20

    config.evaluation = True
    config.evaluation_episodes = 1000
    config.evaluation_interval = 6000
    config.evaluation_static = True
    config.evaluation_deterministic_actions = True
    config.render = False

    config.loggers = ["csv"]
    config.create_json = True

    save_dir = (
        Path("evaluation_results")
        / "evaluation"
        / f"{policy_name}_{condition_name}"
    ).resolve()

    save_dir.mkdir(parents=True, exist_ok=True)
    config.save_folder = str(save_dir)

    config.checkpoint_interval = 0
    config.checkpoint_at_end = False
    config.restore_file = str(checkpoint)

    # Fixed seed for comparable evaluation conditions
    experiment = Experiment(
        task=task,
        algorithm_config=algorithm_config,
        model_config=model_config,
        critic_model_config=critic_model_config,
        seed=42,
        config=config,
    )

    try:
        experiment.evaluate()
    finally:
        experiment.close()

    print(f"Finished: {policy_name} / {condition_name}")


def plot_results():
    probabilities = [
        values["probability"] for values in CONDITIONS.values()
    ]

    plt.figure(figsize=(12, 7))

    for policy_name, model_cfg in MODELS.items():
        means = []

        for condition_name, condition_values in CONDITIONS.items():

            folder = (
                Path("evaluation_results")
                / "evaluation"
                / f"{policy_name}_{condition_name}"
            )

            csv_files = list(
                folder.rglob("eval_reward_episode_reward_mean.csv")
            )

            if not csv_files:
                print(f"No CSV found for {policy_name}_{condition_name}")
                means.append(float("nan"))
                continue

            df = pd.read_csv(csv_files[0], header=None)
            df = df.apply(pd.to_numeric, errors="coerce").dropna()

            if df.empty:
                means.append(float("nan"))
                continue

            # Average the recorded evaluation rewards
            reward = float(df.iloc[:, -1].mean())
            means.append(reward)

            print(
                f"{policy_name} ({condition_name}): {reward:.3f}"
            )

        plt.plot(
            probabilities,
            means,
            marker="o",
            linewidth=2,
            label=model_cfg["label"],
        )

    plt.xlabel("Freeze Probability (p)")
    plt.ylabel("Mean Episode Reward")
    plt.title(
        f"MAPPO Performance Under Different Freeze Probabilities (k={FREEZE_DURATION})"
    )
    plt.xticks(probabilities)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    graphs_folder = Path("evaluation_results") / "graphs"
    graphs_folder.mkdir(parents=True, exist_ok=True)

    graph_path = graphs_folder / "mappo_evaluation_comparison.png"

    plt.savefig(graph_path, dpi=300, bbox_inches="tight")
    print(f"Graph saved to: {graph_path}")

    plt.show()
    plt.close()


def main():
    resolved_checkpoints = {
        name: find_checkpoint(cfg["folder"])
        for name, cfg in MODELS.items()
    }

    # Evaluate every model under every freeze condition
    for policy_name, checkpoint in resolved_checkpoints.items():
        for condition_name, condition_values in CONDITIONS.items():

            evaluate_checkpoint(
                checkpoint=checkpoint,
                policy_name=policy_name,
                model_cfg=MODELS[policy_name],
                freeze_probability=condition_values["probability"],
                freeze_duration=condition_values["duration"],
                condition_name=condition_name,
            )

    # Plot after all evaluations are complete
    plot_results()


if __name__ == "__main__":
    main()
