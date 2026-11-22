
from benchmarl.algorithms import MappoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig

from freeze import FreezeBalanceTask
from pathlib import Path


def main():

    # Load the original Balance task configuration
    original_task = VmasTask.BALANCE.get_from_yaml()

    # Create our custom Balance task
    task = FreezeBalanceTask(
        name="BALANCE",
        config=original_task.config.copy()
    )

    # Environment configuration
    task.config["n_agents"] = 4

    # Freeze event configuration
    task.config["freeze_probability"] = 0.10
    task.config["freeze_duration"] = 5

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

    experiment_config.max_n_iters = 200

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

    experiment_config.save_folder = "evaluation_results/freeze"

    # Create experiment
    experiment = Experiment(
        task=task,
        algorithm_config=algorithm_config,
        model_config=model_config,
        critic_model_config=critic_model_config,
        seed=0,
        config=experiment_config
    )

    # Start training
    experiment.run()


if __name__ == "__main__":
    main()
