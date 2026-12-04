from pathlib import Path
from benchmarl.algorithms import MappoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig

from freeze import FreezeBalanceTask


def run_training(run_name, freeze_prob, freeze_dur, use_teammate_obs, oracle_flag, seed=0):
    original_task = VmasTask.BALANCE.get_from_yaml()

    task = FreezeBalanceTask(
        name="BALANCE",
        config=original_task.config.copy(),
    )

    task.config["n_agents"] = 4
    task.config["freeze_probability"] = freeze_prob
    task.config["freeze_duration"] = freeze_dur
    task.config["use_teammate_obs"] = use_teammate_obs
    task.config["oracle_freeze_flag"] = oracle_flag

    algorithm_config = MappoConfig.get_from_yaml()
    model_config = MlpConfig.get_from_yaml()
    critic_model_config = MlpConfig.get_from_yaml()

    experiment_config = ExperimentConfig.get_from_yaml()
    experiment_config.share_policy_params = True
    experiment_config.sampling_device = "cpu"
    experiment_config.train_device = "cpu"

    # Train longer with a lower learning rate to stabilize noisy freeze updates
    experiment_config.max_n_iters = 400
    experiment_config.lr = 1e-4

    experiment_config.on_policy_collected_frames_per_batch = 6000
    experiment_config.on_policy_n_envs_per_worker = 10
    experiment_config.on_policy_minibatch_size = 400
    experiment_config.on_policy_n_minibatch_iters = 10

    experiment_config.evaluation = True
    experiment_config.evaluation_episodes = 10
    experiment_config.render = False

    # Enable both CSV and TensorBoard logging
    experiment_config.loggers = ["csv", "tensorboard"]

    experiment_config.checkpoint_interval = 60000
    experiment_config.checkpoint_at_end = True

    save_dir = Path(f"evaluation_results/{run_name}").resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    experiment_config.save_folder = str(save_dir)

    experiment = Experiment(
        task=task,
        algorithm_config=algorithm_config,
        model_config=model_config,
        critic_model_config=critic_model_config,
        seed=seed,
        config=experiment_config,
    )
    experiment.run()


if __name__ == "__main__":
    # Retrain freeze-based policies at 400 iters (2.4M frames) and lr=1e-4
    run_training(
        run_name="freeze",
        freeze_prob=0.10,
        freeze_dur=5,
        use_teammate_obs=False,
        oracle_flag=False,
        seed=0,
    )

    run_training(
        run_name="freeze_teammate_obs",
        freeze_prob=0.10,
        freeze_dur=5,
        use_teammate_obs=True,
        oracle_flag=False,
        seed=0,
    )

    run_training(
        run_name="freeze_oracle_obs",
        freeze_prob=0.10,
        freeze_dur=5,
        use_teammate_obs=True,
        oracle_flag=True,
        seed=0,
    )

    run_training(
        run_name="baseline_teammate_obs",
        freeze_prob=0.0,
        freeze_dur=5,
        use_teammate_obs=True,
        oracle_flag=False,
        seed=0,
    )

    run_training(
        run_name="baseline",
        freeze_prob=0.0,
        freeze_dur=5,
        use_teammate_obs=False,
        oracle_flag=False,
        seed=0,
    )