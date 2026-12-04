from pathlib import Path
import random

from networkx import config

from benchmarl.algorithms import MappoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from freeze import FreezeBalanceTask

#checkpoint locations
BASELINE_CHECKPOINT = Path(
    "evaluation_results/baseline/mappo_balance_mlp/checkpoints/checkpoint_1200000.pt"
)

FREEZE_CHECKPOINT = Path(
    "evaluation_results/freeze/mappo_balance_mlp/checkpoints/checkpoint_1200000.pt"
)

#freeze evaluation conditions
freeze_probabilities = [0.05, 0.10, 0.20, 0.30]
freeze_durations = [15]

#create evaluation environment
def create_task(freeze_probability, freeze_duration):

    original_task = VmasTask.BALANCE.get_from_yaml()

    task = FreezeBalanceTask(
        name="BALANCE",
        config=original_task.config.copy()
    )

    task.config["n_agents"] = 4
    task.config["freeze_probability"] = freeze_probability
    task.config["freeze_duration"] = freeze_duration

    return task

# evaluate one checkpoint
def evaluate_checkpoint(checkpoint, policy_name, freeze_probability, freeze_duration,condition_name):
    print(f"Policy: {policy_name}")
    print(f"Evaluation condition: {condition_name}")
    print()

    #create environment
    task = create_task(freeze_probability, freeze_duration)

    #load MAPPO and model configs
    algorithm_config = MappoConfig.get_from_yaml()

    model_config = MlpConfig.get_from_yaml()
    critic_model_config = MlpConfig.get_from_yaml()

    #create evaluation
    config = ExperimentConfig.get_from_yaml()

    config.share_policy_params = True

    config.sampling_device = "cpu"
    config.train_device = "cpu"

    config.on_policy_collected_frames_per_batch = 6000
    config.on_policy_n_envs_per_worker = 10
    config.on_policy_minibatch_size = 400
    config.on_policy_n_minibatch_iters = 10

    config.max_n_iters = 20

    #evaluation settings
    config.evaluation = True
    config.evaluation_episodes = 1000
    config.evaluation_interval = 6000
    config.evaluation_static = True
    config.evaluation_deterministic_actions = True

    config.render = False

    #save evaluation logs separately

    config.loggers = ["csv"]
    config.create_json = True

    output_folder = (
        Path("evaluation_results")
        / "evaluation"
        / f"{policy_name}_{condition_name}"
    )

    # Create all parent directories before BenchMARL initializes
    output_folder.mkdir(parents=True, exist_ok=True)

    config.save_folder = str(output_folder)
    config.checkpoint_interval = 0
    config.checkpoint_at_end = False

    #load trained policy
    config.restore_file = str(checkpoint)

    seed = random.randint(200, 500)

    experiment = Experiment(
        task=task,
        algorithm_config=algorithm_config,
        model_config=model_config,
        critic_model_config=critic_model_config,
        seed=seed,
        config=config
    )

    #run evaluation
    experiment.evaluate()

    print(f"Finished: {policy_name} / {condition_name}")


def main():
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

        means.append(reward)
        labels.append(name)

        print(f"{name}: {reward}")

    if not means:
        print("No evaluation results found.")
        return

    # Plot
    plt.figure(figsize=(12, 7))

    plt.bar(labels, means)

    plt.ylabel("Mean Episode Reward")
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



