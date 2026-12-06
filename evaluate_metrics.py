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
    "baseline_v2": {
        "folder": Path("evaluation_results/baseline"),
        "label": "Baseline (Clean, No Teammate Obs)",
        "use_teammate_obs": False,
        "oracle_freeze_flag": False,
    },
    "freeze_k8": {
        "folder": Path("evaluation_results/freeze"),
        "label": "Freeze-Trained (No Teammate Obs)",
        "use_teammate_obs": False,
        "oracle_freeze_flag": False,
    },
    "baseline_teammate_obs_v2": {
        "folder": Path("evaluation_results/baseline_teammate_obs"),
        "label": "Clean + Anonymous Teammate Obs",
        "use_teammate_obs": True,
        "oracle_freeze_flag": False,
    },
    "freeze_teammate_obs_k8": {
        "folder": Path("evaluation_results/freeze_teammate_obs"),
        "label": "Freeze-Trained + Anonymous Teammate Obs (Stage 4)",
        "use_teammate_obs": True,
        "oracle_freeze_flag": False,
    },
    "freeze_oracle_obs_k8": {
        "folder": Path("evaluation_results/freeze_oracle_obs"),
        "label": "Freeze-Trained + Oracle Flag (Upper Bound)",
        "use_teammate_obs": True,
        "oracle_freeze_flag": True,
    },
}

PROBABILITIES = [0.00, 0.05, 0.10, 0.20, 0.30]
FREEZE_DURATION = 8
NUM_EVAL_EPISODES = 1000
BATCH_ENVS = 100


def find_checkpoint(base_folder: Path) -> Path:
    matches = sorted(base_folder.rglob("checkpoint_2400000.pt"))
    if not matches:
        raise FileNotFoundError(f"No checkpoint_2400000.pt found under {base_folder}")
    return matches[-1]


def load_policy_and_env(checkpoint: Path, model_cfg: dict, freeze_prob: float):
    original_task = VmasTask.BALANCE.get_from_yaml()
    task = FreezeBalanceTask(name="BALANCE", config=original_task.config.copy())
    task.config["n_agents"] = 4
    task.config["freeze_probability"] = freeze_prob
    task.config["freeze_duration"] = FREEZE_DURATION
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

            raw_done = td["next", "done"] if "done" in td["next"].keys() else td["next", "agents", "done"]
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
        spacing_raw = torch.where(use_last, scenario.last_ep_spacing_sum, scenario.ep_spacing_sum)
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


def main():
    rows = []
    for model_key, cfg in MODELS.items():
        ckpt = find_checkpoint(cfg["folder"])
        for p in PROBABILITIES:
            print(f"Evaluating {model_key} at p={p:.2f} (k={FREEZE_DURATION})...")
            policy, env = load_policy_and_env(ckpt, cfg, p)
            metrics = evaluate_all_metrics(policy, env, NUM_EVAL_EPISODES)
            metrics["model"] = model_key
            metrics["label"] = cfg["label"]
            metrics["p"] = p
            metrics["frozen_fraction"] = (p * FREEZE_DURATION) / (1.0 + p * FREEZE_DURATION)
            rows.append(metrics)
            env.close()

    df = pd.DataFrame(rows)
    out_csv = Path("evaluation_results/detailed_metrics_k8.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved all metrics to {out_csv}")
    print(df.to_string(index=False))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    plot_specs = [
        ("mean_reward", "Mean Episode Reward", axes[0, 0]),
        ("drop_rate", "Package/Line Drop Rate (%)", axes[0, 1]),
        ("mean_balance_error_rad", "Mean Beam Tilt |theta| (rad)", axes[1, 0]),
        ("mean_recovery_steps", "Mean Recovery Time (Steps)", axes[1, 1]),
    ]

    for col, ylabel, ax in plot_specs:
        for model_key, cfg in MODELS.items():
            sub = df[df["model"] == model_key]
            ax.plot(sub["p"], sub[col], marker="o", linewidth=2, label=cfg["label"])
        ax.set_xlabel("Freeze Probability (p)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(PROBABILITIES)
        ax.grid(True, alpha=0.3)

    axes[0, 0].legend(fontsize=8)
    plt.suptitle(f"Multi-Metric Robustness Evaluation (k = {FREEZE_DURATION})", fontsize=13)
    plt.tight_layout()
    plt.savefig("evaluation_results/multi_metric_comparison_k8.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
