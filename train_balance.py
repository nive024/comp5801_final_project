from benchmarl.algorithms import MappoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig

from pathlib import Path

def main():

    task = VmasTask.BALANCE.get_from_yaml()

    task.config["n_agents"] = 4 #use four agents

    #load MAPPO algorithm
    algorithm_config = MappoConfig.get_from_yaml()

    #load NN models
    model_config = MlpConfig.get_from_yaml()
    critic_model_cofnig = MlpConfig.get_from_yaml()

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

    experiment_config.save_folder = "evaluation_results/baseline"


    experiment = Experiment(
        task=task,
        algorithm_config=algorithm_config,
        model_config=model_config,
        critic_model_config=critic_model_cofnig,
        seed=0,
        config=experiment_config
    )


    experiment.run()


if __name__ == "__main__":
    main()

    # import pandas as pd
    # import matplotlib.pyplot as plt

    # # Load training results
    # df = pd.read_csv(r"")

    # # Plot mean reward
    # print(df.keys())
    # plt.plot(df["Col 1"], df["Col 2"])

    # plt.xlabel("Training Iteration")
    # plt.ylabel("Mean Reward")
    # plt.title("MAPPO Training Performance")

    # plt.grid()
    # plt.show()
