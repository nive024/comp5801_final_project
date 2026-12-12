
from benchmarl.algorithms import MappoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig

from freeze import FreezeBalanceTask
from pathlib import Path




FREEZE_PROBABILITIES = [0.05, 0.10, 0.20, 0.30]
FREEZE_DURATIONS = [5, 10, 15]

# Training settings
NUM_ITERATIONS = 400
SEED = 0

BASE_SAVE_FOLDER = Path("evaluation_results/freeze")


def train_model(p, k):

    print("\n" + "=" * 60)
    print(f"Starting training: p={p}, k={k}")
    print("=" * 60)

    # Create a separate output folder for this combination
    combination_name = f"p_{p:.2f}_k_{k}"
    save_folder = BASE_SAVE_FOLDER / combination_name
    save_folder.mkdir(parents=True, exist_ok=True)

    # Load the original Balance task configuration
    original_task = VmasTask.BALANCE.get_from_yaml()

    # Create a fresh custom Balance task
    task = FreezeBalanceTask(
        name="BALANCE",
        config=original_task.config.copy()
    )

    # Environment configuration
    task.config["n_agents"] = 4

    # Freeze event configuration
    task.config["freeze_probability"] = p
    task.config["freeze_duration"] = k

    # Load MAPPO
    algorithm_config = MappoConfig.get_from_yaml()

    # Load actor and critic networks
    model_config = MlpConfig.get_from_yaml()
    critic_model_config = MlpConfig.get_from_yaml()

    # Experiment configuration
    experiment_config = ExperimentConfig.get_from_yaml()

    experiment_config.share_policy_params = True

    experiment_config.sampling_device = "cpu"
    experiment_config.train_device = "cpu"

    experiment_config.max_n_iters = NUM_ITERATIONS

    experiment_config.on_policy_collected_frames_per_batch = 6000
    experiment_config.on_policy_n_envs_per_worker = 10

    experiment_config.on_policy_minibatch_size = 400
    experiment_config.on_policy_n_minibatch_iters = 10

    experiment_config.evaluation = True
    experiment_config.evaluation_episodes = 10

    experiment_config.render = False

    experiment_config.loggers = ["csv"]

    experiment_config.checkpoint_interval = 6000
    experiment_config.checkpoint_at_end = True

    # Each p/k combination gets its own folder
    experiment_config.save_folder = str(save_folder)

    # Create experiment
    experiment = Experiment(
        task=task,
        algorithm_config=algorithm_config,
        model_config=model_config,
        critic_model_config=critic_model_config,
        seed=SEED,
        config=experiment_config
    )

    # Start training
    experiment.run()

    # Add p and k to checkpoint filenames
    checkpoint_files = list(save_folder.rglob("*.pt"))

    for checkpoint in checkpoint_files:

        if combination_name in checkpoint.stem:
            continue

        new_name = (
            f"{checkpoint.stem}_{combination_name}"
            f"{checkpoint.suffix}"
        )

        checkpoint.rename(checkpoint.with_name(new_name))

    print(f"\nFinished training: p={p}, k={k}")
    print(f"Results saved in: {save_folder}")


def main():

    total_experiments = (
        len(FREEZE_PROBABILITIES) * len(FREEZE_DURATIONS)
    )

    print(f"Total models to train: {total_experiments}")

    experiment_number = 0

    # Train one separate model for every p/k combination
    for p in FREEZE_PROBABILITIES:
        for k in FREEZE_DURATIONS:

            experiment_number += 1

            print(
                f"\nExperiment {experiment_number}/{total_experiments}"
            )

            train_model(p, k)

    print("\nAll training experiments completed!")


if __name__ == "__main__":
    main()
