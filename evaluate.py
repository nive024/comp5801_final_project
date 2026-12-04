from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from networkx import config

from benchmarl.algorithms import MappoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from freeze import FreezeBalanceTask


from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

<<<<<<< HEAD
#freeze evaluation conditions
freeze_probabilities = [0.05, 0.10, 0.20, 0.30]
freeze_durations = [15]

#create evaluation environment
def create_task(freeze_probability, freeze_duration):
=======
from benchmarl.algorithms import MappoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig
>>>>>>> 038ee3c0e1b8ef19b36dc0c31731fb92eed77bf9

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

CONDITIONS = {
    "p_0.00": 0.00,
    "p_0.05": 0.05,
    "p_0.10": 0.10,
    "p_0.20": 0.20,
    "p_0.30": 0.30,
}


def find_checkpoint(base_folder: Path) -> Path:
    matches = sorted(base_folder.rglob("checkpoint_2400000.pt"))
    if not matches:
        raise FileNotFoundError(f"No checkpoint_2400000.pt found under {base_folder}")
    return matches[-1]


def create_task(freeze_probability: float, use_teammate_obs: bool, oracle_freeze_flag: bool):
    original_task = VmasTask.BALANCE.get_from_yaml()

    task = FreezeBalanceTask(
        name="BALANCE",
        config=original_task.config.copy(),
    )

    task.config["n_agents"] = 4
    task.config["freeze_probability"] = freeze_probability
<<<<<<< HEAD
    task.config["freeze_duration"] = freeze_duration

    return task

# evaluate one checkpoint
def evaluate_checkpoint(checkpoint, policy_name, freeze_probability, freeze_duration,condition_name):
    print(f"Policy: {policy_name}")
    print(f"Evaluation condition: {condition_name}")
    print()

    #create environment
    task = create_task(freeze_probability, freeze_duration)
=======
    task.config["freeze_duration"] = 5
    task.config["use_teammate_obs"] = use_teammate_obs
    task.config["oracle_freeze_flag"] = oracle_freeze_flag

    return task


def evaluate_checkpoint(checkpoint: Path, policy_name: str, model_cfg: dict, freeze_probability: float, condition_name: str):
    print(f"Evaluating: {policy_name} | {condition_name}")
>>>>>>> 038ee3c0e1b8ef19b36dc0c31731fb92eed77bf9

    task = create_task(
        freeze_probability=freeze_probability,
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

<<<<<<< HEAD
    #save evaluation logs separately

    config.loggers = ["csv"]
    config.create_json = True

    output_folder = (
        Path("evaluation_results")
        / "evaluation"
        / f"{policy_name}_{condition_name}"
    )
=======
    config.loggers = ["csv"]
    config.create_json = True

    save_dir = (Path("evaluation_results") / "evaluation" / f"{policy_name}_{condition_name}").resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    config.save_folder = str(save_dir)
>>>>>>> 038ee3c0e1b8ef19b36dc0c31731fb92eed77bf9

    # Create all parent directories before BenchMARL initializes
    output_folder.mkdir(parents=True, exist_ok=True)

    config.save_folder = str(output_folder)
    config.checkpoint_interval = 0
    config.checkpoint_at_end = False
    config.restore_file = str(checkpoint)

    # Fixed seed ensures every policy faces the exact same initial spawns and freeze timings
    experiment = Experiment(
        task=task,
        algorithm_config=algorithm_config,
        model_config=model_config,
        critic_model_config=critic_model_config,
        seed=42,
        config=config,
    )

    experiment.evaluate()


def main():
<<<<<<< HEAD
    checkpoints = {
        "baseline": BASELINE_CHECKPOINT,
        "freeze": FREEZE_CHECKPOINT
    }

    conditions = {
    "no_freezes": {
        "probability": 0.0,
        "duration": 0
        }
    }

    for probability in freeze_probabilities:
        for duration in freeze_durations:

            p_label = f"{probability:.2f}".replace(".", "")
            condition_name = f"freeze_p{p_label}_k{duration}"

            conditions[condition_name] = {
                "probability": probability,
                "duration": duration
            }

    # #make sure checkpoints exist
    # for name, checkpoint in checkpoints.items():
    #     if not checkpoint.exists():
    #         raise FileExistsError("directory not found")
=======
    resolved_checkpoints = {
        name: find_checkpoint(cfg["folder"]) for name, cfg in MODELS.items()
    }

    for policy_name, checkpoint in resolved_checkpoints.items():
        for condition_name, probability in CONDITIONS.items():
            evaluate_checkpoint(
                checkpoint=checkpoint,
                policy_name=policy_name,
                model_cfg=MODELS[policy_name],
                freeze_probability=probability,
                condition_name=condition_name,
            )
>>>>>>> 038ee3c0e1b8ef19b36dc0c31731fb92eed77bf9

    # #evaluate every policy under every condition
    # for policy_name, checkpoint in checkpoints.items():
    #     for condition_name, condition_values in conditions.items():

    #         evaluate_checkpoint(
    #             checkpoint=checkpoint,
    #             policy_name=policy_name,
    #             freeze_probability=condition_values["probability"],
    #             freeze_duration=condition_values["duration"],
    #             condition_name=condition_name
    #         )

<<<<<<< HEAD
    #plot the results
    plot_results(conditions)

def plot_results(conditions):
    results = {}

    for policy_name in ["baseline", "freeze"]:

        for condition_name, condition_values in conditions.items():

            # Create readable graph labels
            if condition_name == "no_freezes":
                label = f"{policy_name.title()} - No Freezes"

            else:
                probability = condition_values["probability"]
                duration = condition_values["duration"]

                label = (
                    f"{policy_name.title()} - "
                    f"Freeze (p={probability:.2f}, k={duration})"
                )

            # Match the actual folder names
            folder = (
                Path("evaluation_results")
                / "evaluation"
                / f"{policy_name}_{condition_name}"
            )

            results[label] = folder

    means = []
    labels = []

    for name, folder in results.items():

        csv_files = list(
            folder.rglob("eval_reward_episode_reward_mean.csv")
        )

        if not csv_files:
            print(f"No CSV found for {name}: {folder}")
            continue

        df = pd.read_csv(csv_files[0], header=None, names=["Iteration", "Mean Reward"])

        reward = df.iloc[:, 1].mean()
=======
    probabilities = list(CONDITIONS.values())
    condition_keys = list(CONDITIONS.keys())

    plt.figure(figsize=(10, 6))

    for policy_name, cfg in MODELS.items():
        means = []
        for cond in condition_keys:
            folder = Path(f"evaluation_results/evaluation/{policy_name}_{cond}")
            csv_files = list(folder.rglob("eval_reward_episode_reward_mean.csv"))

            if not csv_files:
                print(f"No CSV found for {policy_name}_{cond}")
                means.append(float("nan"))
                continue

            df = pd.read_csv(csv_files[0], header=None)
            df = df.apply(pd.to_numeric, errors="coerce").dropna()

            if df.empty:
                means.append(float("nan"))
                continue
>>>>>>> 038ee3c0e1b8ef19b36dc0c31731fb92eed77bf9

            reward = float(df.iloc[:, -1].to_numpy()[-1])
            means.append(reward)
            print(f"{policy_name} ({cond}): {reward:.3f}")

<<<<<<< HEAD
        print(f"{name}: {reward}")

    if not means:
        print("No evaluation results found.")
        return

    # Plot
    plt.figure(figsize=(12, 7))

    plt.bar(labels, means)
=======
        plt.plot(probabilities, means, marker="o", linewidth=2, label=cfg["label"])
>>>>>>> 038ee3c0e1b8ef19b36dc0c31731fb92eed77bf9

    plt.xlabel("Freeze Probability (p)")
    plt.ylabel("Mean Episode Reward")
<<<<<<< HEAD
    plt.title(
        "MAPPO Performance: Baseline vs. Freeze-Trained Policies"
    )

    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    # Save graph
    graphs_folder = Path("evaluation_results") / "graphs"
    graphs_folder.mkdir(parents=True, exist_ok=True)

    graph_path = graphs_folder / "mappo_evaluation_comparison.png"

    plt.savefig(graph_path, dpi=300, bbox_inches="tight")

    print(f"Graph saved to: {graph_path}")

    plt.show()
    plt.close()
    
if __name__ == "__main__":
    main()
    
    

    # import pandas as pd
    # import matplotlib.pyplot as plt

    ##  Load training results
    # for folder in Path("evaluation_results/evaluation").rglob("eval_reward_episode_reward_mean.csv"):
    #     df = pd.read_csv(folder, names=["Col 1", "Col 2"])

    #     # Plot mean reward
    #     print(df.keys())
    #     plt.plot(df["Col 1"], df["Col 2"])

    #     plt.xlabel("Training Iteration")
    #     plt.ylabel("Mean Reward")
    #     plt.title("MAPPO Training Performance")

    #     plt.grid()
    #     plt.show()



=======
    plt.title("Stage 4 (400 Iters, lr=1e-4, k=5)")
    plt.xticks(probabilities)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("evaluation_results/stage4_comparison.png", dpi=300)
    plt.show()
>>>>>>> 038ee3c0e1b8ef19b36dc0c31731fb92eed77bf9
