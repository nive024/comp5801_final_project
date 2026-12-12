
from pathlib import Path

from benchmarl.algorithms import MappoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig

from freeze import FreezeBalanceTask


# --------------------------------------------------
# EXPERIMENT COMBINATIONS
# --------------------------------------------------

FREEZE_PROBABILITIES = [0.05, 0.1, 0.20, 0.30]
FREEZE_DURATIONS = [5, 10, 15]

SEED = 0

BASE_SAVE_DIR = Path("evaluation_results")


def run_training(
    model_type,
    freeze_prob,
    freeze_dur,
    use_teammate_obs,
    oracle_flag,
    seed=0,
):

    print("\n" + "=" * 60)
    print(f"Starting: {model_type['name']}")
    print(f"Freeze probability: {freeze_prob}")
    print(f"Freeze duration: {freeze_dur}")
    print(f"Teammate observations: {use_teammate_obs}")
    print(f"Oracle freeze flag: {oracle_flag}")
    print("=" * 60)

    # Create a separate folder for this experiment
    # save_dir = (BASE_SAVE_DIR / run_name).resolve()
    # save_dir.mkdir(parents=True, exist_ok=True)

    combination_name = f"p_{freeze_prob:.2f}_k_{freeze_dur}"
    save_dir = BASE_SAVE_DIR / model_type['name'] / combination_name
    save_dir.mkdir(parents=True, exist_ok=True)

    # Load the original Balance task configuration
    original_task = VmasTask.BALANCE.get_from_yaml()

    task = FreezeBalanceTask(
        name="BALANCE",
        config=original_task.config.copy(),
    )

    # Environment configuration
    task.config["n_agents"] = 4
    task.config["freeze_probability"] = freeze_prob
    task.config["freeze_duration"] = freeze_dur
    task.config["use_teammate_obs"] = use_teammate_obs
    task.config["oracle_freeze_flag"] = oracle_flag

   

    # Load MAPPO and network configurations
    algorithm_config = MappoConfig.get_from_yaml()
    model_config = MlpConfig.get_from_yaml()
    critic_model_config = MlpConfig.get_from_yaml()

    # Experiment configuration
    experiment_config = ExperimentConfig.get_from_yaml()

    experiment_config.share_policy_params = True

    experiment_config.sampling_device = "cpu"
    experiment_config.train_device = "cpu"

    # Training settings
    experiment_config.max_n_iters = 400
    experiment_config.lr = 1e-4

    experiment_config.on_policy_collected_frames_per_batch = 6000
    experiment_config.on_policy_n_envs_per_worker = 10
    experiment_config.on_policy_minibatch_size = 400
    experiment_config.on_policy_n_minibatch_iters = 10

    # Evaluation and logging
    experiment_config.evaluation = True
    experiment_config.evaluation_episodes = 10
    experiment_config.render = False

    experiment_config.loggers = ["csv", "tensorboard"]

    # Checkpoint settings
    experiment_config.checkpoint_interval = 60000
    experiment_config.checkpoint_at_end = True

    experiment_config.save_folder = str(save_dir)

    # Create experiment
    experiment = Experiment(
        task=task,
        algorithm_config=algorithm_config,
        model_config=model_config,
        critic_model_config=critic_model_config,
        seed=seed,
        config=experiment_config,
    )

    # Train model
    experiment.run()

    
    print(f"\nFinished training: {model_type['name']} with p={freeze_prob:.2f}, k={freeze_dur}")
    print(f"Results saved in: {save_dir}")


def main():

    # These are the two freeze-based model configurations
    freeze_model_types = [
        {
                    "name": "freeze_oracle_obs",
                    "use_teammate_obs": True,
                    "oracle_flag": True,
        },
        
        {
            "name": "freeze_teammate_obs",
            "use_teammate_obs": True,
            "oracle_flag": False,
        },
        
    ]

    # Train each freeze-based model for every p/k combination
    total_freeze_runs = (
        len(freeze_model_types)
        * len(FREEZE_PROBABILITIES)
        * len(FREEZE_DURATIONS)
    )

    run_number = 0

    for model_type in freeze_model_types:

        for p in FREEZE_PROBABILITIES:

            for k in FREEZE_DURATIONS:

                run_number += 1

                run_name = (
                    f"{model_type['name']}_p_{p:.2f}_k_{k}"
                )

                print(
                    f"\nFreeze experiment "
                    f"{run_number}/{total_freeze_runs}"
                )

                run_training(
                    model_type=model_type,
                    freeze_prob=p,
                    freeze_dur=k,
                    use_teammate_obs=model_type["use_teammate_obs"],
                    oracle_flag=model_type["oracle_flag"],
                    seed=SEED,
                )

    #Train the two baseline models once.
    #Freeze duration does not matter when p = 0.
    baseline_models = [
        {
            "name": "baseline_teammate_obs",
            "use_teammate_obs": True,
            "oracle_flag": False,
        },
        {
            "name": "baseline",
            "use_teammate_obs": False,
            "oracle_flag": False,
        },
    ]

    for model_type in baseline_models:

        run_name = f"{model_type['name']}_p_0.00"

        run_training(
            model_type=model_type,
            freeze_prob=0.0,
            freeze_dur=5,
            use_teammate_obs=model_type["use_teammate_obs"],
            oracle_flag=model_type["oracle_flag"],
            seed=SEED,
        )

    print("\n" + "=" * 60)
    print("ALL TRAINING EXPERIMENTS COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
