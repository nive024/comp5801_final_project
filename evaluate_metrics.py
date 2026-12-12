from pathlib import Path
import torch
import pandas as pd
import matplotlib.pyplot as plt

from benchmarl.algorithms import MappoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig

from freeze import FreezeBalanceTask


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



ORACLE_TRAINING_COMBINATIONS = [
    (0.20, 5),
    (0.20, 10),
    (0.20, 15),
    (0.30, 5),
    (0.30, 10),
    (0.30, 15),
]


PROBABILITIES = [0.00, 0.05, 0.10, 0.20, 0.30]
FREEZE_DURATIONS = [5, 10, 15]

NUM_EVAL_EPISODES = 1000
BATCH_ENVS = 100

# # One no-freeze condition, followed by all 12 freeze conditions.
# EVAL_CONDITIONS = [(0.00, 0)] + [
#     (p, k)
#     for p in PROBABILITIES
#     for k in FREEZE_DURATIONS
# ]

METRIC_PLOTS = [
    ("success_rate", "Success Rate (%)", "Success Rate Comparison", "success_rate_comparison_k5_10_15.png"),
    ("drop_rate", "Package/Line Drop Rate (%)", "Drop Rate Comparison", "drop_rate_comparison_k5_10_15.png"),
    ("mean_balance_error_rad", "Mean Beam Tilt |theta| (rad)", "Mean Balance Error Comparison", "balance_error_comparison_k5_10_15.png"),
    ("mean_recovery_steps", "Mean Recovery Time (Steps)", "Mean Recovery Time Comparison", "recovery_time_comparison_k5_10_15.png"),
    ("mean_robot_spacing", "Mean Robot Spacing", "Mean Robot Spacing Comparison", "robot_spacing_comparison_k5_10_15.png"),
    ("mean_completion_steps", "Mean Completion Time (Steps)", "Mean Completion Time Comparison", "completion_time_comparison_k5_10_15.png"),
]


def find_checkpoint(base_folder: Path) -> Path:
    matches = sorted(base_folder.rglob("checkpoint_2400000.pt"))
    if not matches:
        raise FileNotFoundError(f"No checkpoint_2400000.pt found under {base_folder}")
    return matches[-1]

# def find_checkpoint(base_folder: Path, train_p: float, train_k: int) -> Path:
#     training_folder = base_folder / f"p_{train_p:.2f}_k_{train_k}"

#     matches = sorted(training_folder.rglob("checkpoint_2400000.pt"))

#     if not matches:
#         raise FileNotFoundError(
#             f"No checkpoint_2400000.pt found under {training_folder}"
#         )

#     if len(matches) > 1:
#         raise RuntimeError(
#             f"Found multiple checkpoints under {training_folder}: {matches}"
#         )

#     return matches[0]


def load_policy_and_env(
    checkpoint: Path, model_cfg: dict, freeze_prob: float, freeze_duration: int
):
    original_task = VmasTask.BALANCE.get_from_yaml()
    task = FreezeBalanceTask(name="BALANCE", config=original_task.config.copy())
    task.config["n_agents"] = 4
    task.config["freeze_probability"] = freeze_prob
    task.config["freeze_duration"] = freeze_duration
    task.config["use_teammate_obs"] = model_cfg["use_teammate_obs"]
    task.config["oracle_freeze_flag"] = model_cfg["oracle_freeze_flag"]
    task.config["package_mass"] = 1

    config = ExperimentConfig.get_from_yaml()
    config.share_policy_params = True
    config.sampling_device = "cpu"
    config.train_device = "cpu"
    config.on_policy_collected_frames_per_batch = 6000
    config.on_policy_n_envs_per_worker = BATCH_ENVS
    config.evaluation_episodes = BATCH_ENVS
    config.evaluation_static = True
    config.evaluation_deterministic_actions = True
    config.loggers = []
    config.restore_file = str(checkpoint)

    exp = Experiment(
        task=task,
        algorithm_config=MappoConfig.get_from_yaml(),
        model_config=MlpConfig.get_from_yaml(),
        critic_model_config=MlpConfig.get_from_yaml(),
        seed=42,
        config=config,
    )
    return exp.policy, exp.test_env


@torch.no_grad()
def evaluate_all_metrics(policy, env, num_episodes=1000):
    base_env = env
    while hasattr(base_env, "base_env"):
        base_env = base_env.base_env

    scenario = base_env._env.scenario
    max_steps = getattr(base_env._env, "max_steps", 200)

    rewards, tilts, spacings, recoveries, successes, drops, completion_times = (
        [], [], [], [], [], [], []
    )

    td = env.reset()
    batch_size = td.batch_size[0]
    batches = max(1, num_episodes // batch_size)

    for b in range(batches):
        if b > 0:
            td = env.reset()

        ep_reward = torch.zeros(batch_size)
        done_mask = torch.zeros(batch_size, dtype=torch.bool)
        comp_step = torch.full((batch_size,), float(max_steps))

        for step in range(max_steps):
            td = policy(td)
            td = env.step(td)

            raw_rew = td["next", "agents", "reward"]
            step_rew = raw_rew.reshape(batch_size, -1).mean(dim=-1)
            ep_reward += torch.where(~done_mask, step_rew, torch.zeros_like(step_rew))

            raw_done = (
                td["next", "done"]
                if "done" in td["next"].keys()
                else td["next", "agents", "done"]
            )
            step_done = raw_done.reshape(batch_size, -1).any(dim=-1)

            newly_done = step_done & (~done_mask)
            comp_step = torch.where(
                newly_done,
                torch.tensor(float(step + 1)),
                comp_step,
            )
            done_mask = done_mask | step_done

            td = td["next"]
            if done_mask.all():
                break

        # Read end-of-episode metrics from the scenario's current/snapshot buffers.
        use_last = scenario.ep_steps == 0
        steps_raw = torch.where(use_last, scenario.last_ep_steps, scenario.ep_steps)
        tilt_raw = torch.where(use_last, scenario.last_ep_tilt_sum, scenario.ep_tilt_sum)
        spacing_raw = torch.where(
            use_last, scenario.last_ep_spacing_sum, scenario.ep_spacing_sum
        )
        rec_sum_raw = torch.where(
            use_last, scenario.last_recovery_times_sum, scenario.recovery_times_sum
        )
        rec_cnt_raw = torch.where(
            use_last, scenario.last_recovery_events_count, scenario.recovery_events_count
        )
        succ_raw = torch.where(use_last, scenario.last_ep_succeeded, scenario.ep_succeeded)
        drop_raw = torch.where(use_last, scenario.last_ep_dropped, scenario.ep_dropped)

        steps_safe = torch.clamp(steps_raw.float(), min=1.0)
        mean_ep_tilt = tilt_raw / steps_safe
        mean_ep_spacing = spacing_raw / steps_safe

        valid_rec = rec_cnt_raw > 0
        mean_ep_rec = torch.where(
            valid_rec,
            rec_sum_raw / torch.clamp(rec_cnt_raw.float(), min=1.0),
            torch.full_like(rec_sum_raw, float("nan")),
        )

        rewards.extend(ep_reward.tolist())
        tilts.extend(mean_ep_tilt.tolist())
        spacings.extend(mean_ep_spacing.tolist())
        recoveries.extend(mean_ep_rec.tolist())
        successes.extend(succ_raw.float().tolist())
        drops.extend(drop_raw.float().tolist())
        completion_times.extend(comp_step.tolist())

    rec_series = pd.Series(recoveries).dropna()
    return {
        "mean_reward": float(pd.Series(rewards).mean()),
        "success_rate": float(pd.Series(successes).mean() * 100.0),
        "drop_rate": float(pd.Series(drops).mean() * 100.0),
        "mean_balance_error_rad": float(pd.Series(tilts).mean()),
        # NaN means no recovery event was observed (e.g. p=0), not 0-step recovery.
        "mean_recovery_steps": float(rec_series.mean()) if not rec_series.empty else float("nan"),
        "mean_robot_spacing": float(pd.Series(spacings).mean()),
        "mean_completion_steps": float(pd.Series(completion_times).mean()),
    }


def plot_metric_1x3(
    df: pd.DataFrame,
    metric_col: str,
    ylabel: str,
    title: str,
    out_path: Path,
):
    plot_probs = [p for p in PROBABILITIES if p > 0]
    fig, axes = plt.subplots(
        1, len(FREEZE_DURATIONS), figsize=(16, 5.5), sharey=True
    )

    for idx, k in enumerate(FREEZE_DURATIONS):
        ax = axes[idx]
        sub_k = df[(df["k"] == k) & (df["p"].isin(plot_probs))]

        for model_key, cfg in MODELS.items():
            sub_m = sub_k[sub_k["model"] == model_key].sort_values("p")
            ax.plot(
                sub_m["p"],
                sub_m[metric_col],
                marker="o",
                markersize=5,
                linewidth=1.8,
                label=cfg["label"],
            )

        ax.set_title(f"Freeze Duration k = {k}", fontsize=11)
        ax.set_xlabel("Freeze Probability (p)", fontsize=10)
        ax.set_xticks(plot_probs)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel(ylabel, fontsize=10)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        frameon=True,
        fontsize=9,
    )

    fig.suptitle(
        title,
        fontsize=18,
        fontweight="bold",
        x=0.06,
        ha="left",
        y=0.98,
    )

    plt.tight_layout(rect=[0.04, 0.14, 0.99, 0.90])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    rows = []
    for k in FREEZE_DURATIONS:
        for model_key, cfg in MODELS.items():
            ckpt = find_checkpoint(cfg["folder"])
            for p in PROBABILITIES:
                print(f"Evaluating {model_key} at k={k}, p={p:.2f}...")
                policy, env = load_policy_and_env(ckpt, cfg, p, k)
                metrics = evaluate_all_metrics(policy, env, NUM_EVAL_EPISODES)
                metrics["model"] = model_key
                metrics["label"] = cfg["label"]
                metrics["k"] = k
                metrics["p"] = p
                metrics["frozen_fraction"] = (p * k) / (1.0 + p * k)
                rows.append(metrics)
                env.close()

    out_dir = Path("evaluation_results")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)
    out_csv = out_dir / "detailed_metrics_k5_10_15.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved all metrics to {out_csv}")
    print(df.to_string(index=False))

    # df = pd.DataFrame(rows)

    # output_file = (
    #     Path("evaluation_results")
    #     / "evaluation"
    #     / f"oracle_metrics_p_{train_p:.2f}_k_{train_k}.csv"
    # )

    # df.to_csv(output_file, index=False)

    # for col, ylabel, title, filename in METRIC_PLOTS:
    #     plot_metric_1x3(df, col, ylabel, title, out_dir / filename)
    #     print(f"Saved {out_dir / filename}")

    

    # out_dir = Path("evaluation_results")
    # csv_dir = out_dir / "oracle_csvs"

    # out_dir.mkdir(parents=True, exist_ok=True)
    # csv_dir.mkdir(parents=True, exist_ok=True)

    # for model_key, cfg in MODELS.items():

    #     for train_p, train_k in ORACLE_TRAINING_COMBINATIONS:

    #         print("\n" + "=" * 70)
    #         print(
    #             f"Training model: {model_key} | "
    #             f"training p={train_p:.2f}, k={train_k}"
    #         )
    #         print("=" * 70)

    #         ckpt = find_checkpoint(
    #             cfg["folder"],
    #             train_p,
    #             train_k
    #         )

    #         print(f"Loading checkpoint: {ckpt}")

    #         rows = []

    #         for eval_p, eval_k in EVAL_CONDITIONS:

    #             condition_name = (
    #                 "no_freezes"
    #                 if eval_p == 0
    #                 else f"freeze_p{int(eval_p * 100):03d}_k{eval_k}"
    #             )

    #             print(
    #                 f"Evaluating training p={train_p:.2f}, "
    #                 f"k={train_k} under {condition_name}..."
    #             )

    #             policy, env = load_policy_and_env(
    #                 ckpt,
    #                 cfg,
    #                 eval_p,
    #                 eval_k
    #             )

    #             metrics = evaluate_all_metrics(
    #                 policy,
    #                 env,
    #                 NUM_EVAL_EPISODES
    #             )

    #             # Model information
    #             metrics["model"] = model_key
    #             metrics["label"] = cfg["label"]

    #             # Training conditions
    #             metrics["training_p"] = train_p
    #             metrics["training_k"] = train_k

    #             # Evaluation conditions
    #             metrics["p"] = eval_p
    #             metrics["k"] = eval_k

    #             metrics["frozen_fraction"] = (
    #                 (eval_p * eval_k) / (1.0 + eval_p * eval_k)
    #                 if eval_p > 0
    #                 else 0.0
    #             )

    #             rows.append(metrics)

    #             env.close()

    #         # Save one CSV for this training combination
    #         df = pd.DataFrame(rows)

    #         output_file = (
    #             csv_dir
    #             / f"oracle_metrics_p_{train_p:.2f}_k_{train_k}.csv"
    #         )

    #         df.to_csv(output_file, index=False)

    #         print(f"\nSaved metrics to: {output_file}")
    #         print(df.to_string(index=False))

    #         # Generate plots for this training combination
    #         plot_dir = out_dir / "oracle_plots" / (
    #             f"training_p_{train_p:.2f}_k_{train_k}"
    #         )
    #         plot_dir.mkdir(parents=True, exist_ok=True)

    #         for col, ylabel, title, filename in METRIC_PLOTS:

    #             plot_filename = (
    #                 f"p_{train_p:.2f}_k_{train_k}_{filename}"
    #             )

    #             plot_metric_1x3(
    #                 df,
    #                 col,
    #                 ylabel,
    #                 title,
    #                 plot_dir / plot_filename
    #             )

    #             print(f"Saved plot: {plot_dir / plot_filename}")

    # print("\nAll oracle evaluations completed.")


if __name__ == "__main__":
    main()