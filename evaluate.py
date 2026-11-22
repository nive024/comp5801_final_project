from pathlib import Path
import random

from benchmarl.algorithms import MappoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig

from freeze import FreezeBalanceTask

#checkpoint locations
BASELINE_CHECKPOINT = Path(
    "evaluation_results/baseline/mappo_balance_mlp/checkpoints/checkpoint_1200000.pt"
)

FREEZE_CHECKPOINT = Path(
    "evaluation_results/freeze/mappo_balance_mlp/checkpoints/checkpoint_1200000.pt"
)

#create evaluation environment
def create_task(freeze_probability):

    original_task = VmasTask.BALANCE.get_from_yaml()

    task = FreezeBalanceTask(
        name="BALANCE",
        config=original_task.config.copy()
    )

    task.config["n_agents"] = 4
    task.config["freeze_probability"] = freeze_probability
    task.config["freeze_duration"] = 5

    return task

# evaluate one checkpoint
def evaluate_checkpoint(checkpoint, policy_name, freeze_probability, condition_name):
    print(f"Policy: {policy_name}")
    print(f"Evaluation condition: {condition_name}")
    print()

    #create environment
    task = create_task(freeze_probability)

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

    
    config.save_folder = str(
        Path("evaluation_results") / "evaluation" /
        f"{policy_name}_{condition_name}"
    )
    Path(f"evaluation_results/evaluation/{policy_name}_{condition_name}").mkdir(parents=True, exist_ok=True)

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
        "no_freezes": 0.0,
        "with_freezes": 0.10
    }

    #make sure checkpoints exist
    for name, checkpoint in checkpoints.items():
        if not checkpoint.exists():
            raise FileExistsError("directory not found")

    #evaluate every policy under every condition
    for policy_name, checkpoint in checkpoints.items():

        for condition_name, probability in conditions.items():

            evaluate_checkpoint(
                checkpoint=checkpoint,
                policy_name=policy_name,
                freeze_probability=probability,
                condition_name=condition_name
            )


if __name__ == "__main__":
    main()


    from pathlib import Path
    import pandas as pd
    import matplotlib.pyplot as plt

    results = {
        "Baseline - No Freezes": Path(
            "evaluation_results/evaluation/baseline_no_freezes"
        ),
        "Baseline - With Freezes": Path(
            "evaluation_results/evaluation/baseline_with_freezes"
        ),
        "Freeze-trained - No Freezes": Path(
            "evaluation_results/evaluation/freeze_no_freezes"
        ),
        "Freeze-trained - With Freezes": Path(
            "evaluation_results/evaluation/freeze_with_freezes"
        ),
    }

    means = []
    labels = []

    for name, folder in results.items():

        csv_files = list(
            folder.rglob("eval_reward_episode_reward_mean.csv")
        )

        if not csv_files:
            print(f"No CSV found for {name}")
            continue

        df = pd.read_csv(csv_files[0])

        print(f"\n{name}")
        print(df.tail())

        # The second column contains the reward metric
        reward = df.iloc[:, 1].mean()

        means.append(reward)
        labels.append(name)

    plt.figure(figsize=(10, 6))

    plt.bar(labels, means)

    plt.ylabel("Mean Episode Reward")
    plt.title("MAPPO Evaluation Comparison")

    plt.xticks(rotation=20, ha="right")
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()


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



