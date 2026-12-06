
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from evaluate import MODELS, FREEZE_DURATIONS, CONDITIONS, FREEZE_PROBABILITIES


def get_mean_reward(policy_name, condition_name):
    folder = (
        Path("evaluation_results")
        / "evaluation"
        / f"{policy_name}_{condition_name}"
    )

    csv_files = list(
        folder.rglob("eval_reward_episode_reward_mean.csv")
    )

    if not csv_files:
        print(f"No CSV found for {policy_name}_{condition_name}")
        return float("nan")

    df = pd.read_csv(csv_files[0], header=None)
    df = df.apply(pd.to_numeric, errors="coerce").dropna()

    if df.empty:
        return float("nan")

    return float(df.iloc[:, -1].mean())

def get_recovery_metrics(policy_name, condition_name):
    """Load recovery-event data for one model and evaluation condition."""

    folder = (
        Path("evaluation_results")
        / "evaluation"
        / f"{policy_name}_{condition_name}"
    )

    csv_files = list(folder.rglob("recovery_metrics.csv"))

    if not csv_files:
        print(f"No recovery data found: {policy_name}_{condition_name}")
        return float("nan"), float("nan")

    # Combine files if more than one exists
    data = pd.concat(
        [pd.read_csv(file) for file in csv_files],
        ignore_index=True
    )

    required_columns = {"recovery_time", "recovered"}

    if not required_columns.issubset(data.columns):
        print(f"Missing recovery columns in {folder}")
        return float("nan"), float("nan")

    # Convert recovery status to Boolean
    recovered = (
        data["recovered"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "1": True, "yes": True,
              "false": False, "0": False, "no": False})
    )

    data["recovered"] = recovered

    # Convert recovery times to numeric values
    data["recovery_time"] = pd.to_numeric(
        data["recovery_time"],
        errors="coerce"
    )

    # Average only successful recovery events
    successful_events = data[
        (data["recovered"] == True)
        & (data["recovery_time"].notna())
    ]

    if successful_events.empty:
        average_recovery_time = float("nan")
    else:
        average_recovery_time = float(
            successful_events["recovery_time"].mean()
        )

    # Recovery rate includes both successful and unsuccessful events
    valid_events = data[data["recovered"].notna()]

    if valid_events.empty:
        recovery_rate = float("nan")
    else:
        recovery_rate = float(
            valid_events["recovered"].mean() * 100
        )

    return average_recovery_time, recovery_rate

def plot_no_freeze_comparison(models, graphs_folder):
    """Graph 1: Compare all models under no-freeze conditions."""

    no_freeze_rewards = []

    for policy_name, model_cfg in models.items():
        reward = get_mean_reward(policy_name, "no_freezes")
        no_freeze_rewards.append(reward)

        print(f"{policy_name} - No freezes: {reward:.3f}")

    labels = [cfg["label"] for cfg in models.values()]

    plt.figure(figsize=(11, 6))
    plt.barh(labels, no_freeze_rewards)

    plt.xlabel("Mean Episode Reward")
    plt.title("Model Performance Under No-Freeze Conditions")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    path = graphs_folder / "no_freeze_comparison.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

    print(f"Saved: {path}")


def plot_freeze_probability_comparison(models, freeze_durations, freeze_probabilities, graphs_folder):
    """Graph 2: Compare reward across freeze probabilities for each duration."""

    probabilities = freeze_probabilities

    fig, axes = plt.subplots(
        1,
        len(freeze_durations),
        figsize=(19, 8),
        sharey=True,
        squeeze=False
    )

    axes = axes.flatten()

    for ax, duration in zip(axes, freeze_durations):

        for policy_name, model_cfg in models.items():

            means = []

            for probability in probabilities:

                p_label = f"{probability:.2f}".replace(".", "")
                condition_name = f"freeze_p{p_label}_k{duration}"

                reward = get_mean_reward(
                    policy_name,
                    condition_name
                )

                means.append(reward)

                print(
                    f"{policy_name} | p={probability:.2f}, "
                    f"k={duration}: {reward:.3f}"
                )

            ax.plot(
                probabilities,
                means,
                marker="o",
                linewidth=2,
                label=model_cfg["label"]
            )

        ax.set_title(f"Freeze Duration k = {duration}")
        ax.set_xlabel("Freeze Probability (p)")
        ax.set_xticks(probabilities)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Mean Episode Reward")

    fig.suptitle(
        "MAPPO Performance Under Different Freeze Conditions",
        fontsize=16,
        y=0.97
    )

    # Get legend after plotting all model lines
    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        fontsize=10,
        frameon=True,
        bbox_to_anchor=(0.5, 0.02)
    )

    fig.tight_layout(rect=[0, 0.25, 1, 0.90])

    path = graphs_folder / "freeze_probability_duration_comparison.png"

    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

    print(f"Saved: {path}")

def plot_performance_degradation(models, freeze_durations, freeze_probabilities, graphs_folder):
    """Graph 3: Compare percentage of performance retained under freezes."""

    probabilities = freeze_probabilities

    fig, axes = plt.subplots(
        1,
        len(freeze_durations),
        figsize=(19, 8),
        sharey=True,
        squeeze=False
    )

    axes = axes.flatten()

    num_models = len(models)
    bar_width = 0.8 / num_models

    for ax, duration in zip(axes, freeze_durations):

        x = range(len(probabilities))

        for i, (policy_name, model_cfg) in enumerate(models.items()):

            baseline_reward = get_mean_reward(
                policy_name,
                "no_freezes"
            )

            retained = []

            for probability in probabilities:

                p_label = f"{probability:.2f}".replace(".", "")
                condition_name = f"freeze_p{p_label}_k{duration}"

                reward = get_mean_reward(
                    policy_name,
                    condition_name
                )

                if (
                    pd.isna(reward)
                    or pd.isna(baseline_reward)
                    or baseline_reward == 0
                ):
                    percentage = float("nan")
                else:
                    percentage = (
                        reward / baseline_reward
                    ) * 100

                retained.append(percentage)

            # Position bars side by side
            positions = [
                value - 0.4 + bar_width / 2 + i * bar_width
                for value in x
            ]

            ax.bar(
                positions,
                retained,
                width=bar_width,
                label=model_cfg["label"]
            )

        ax.axhline(
            100,
            color="black",
            linestyle="--",
            linewidth=1,
            label="No-freeze performance (100%)"
        )

        ax.set_title(f"Freeze Duration k = {duration}")
        ax.set_xlabel("Freeze Probability (p)")
        ax.set_xticks(list(x))
        ax.set_xticklabels([f"{p:.2f}" for p in probabilities])
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Performance Retained (%)")

    fig.suptitle(
        "Performance Retained Under Different Freeze Conditions",
        fontsize=16,
        y=0.97
    )

    # Get legend entries
    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        fontsize=10,
        frameon=True,
        bbox_to_anchor=(0.5, 0.02)
    )

    fig.tight_layout(rect=[0, 0.27, 1, 0.90])

    path = graphs_folder / "performance_retained_comparison.png"

    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

    print(f"Saved: {path}")

def plot_average_recovery_time(
    models,
    freeze_durations,
    freeze_probabilities,
    graphs_folder
):
    """Graph 4: Compare average recovery time across models."""

    fig, axes = plt.subplots(
        1,
        len(freeze_durations),
        figsize=(19, 8),
        sharey=True,
        squeeze=False
    )

    axes = axes.flatten()

    num_models = len(models)
    bar_width = 0.8 / num_models

    for ax, duration in zip(axes, freeze_durations):

        x = range(len(freeze_probabilities))

        for i, (policy_name, model_cfg) in enumerate(models.items()):

            recovery_times = []

            for probability in freeze_probabilities:

                p_label = f"{probability:.2f}".replace(".", "")
                condition_name = f"freeze_p{p_label}_k{duration}"

                average_time, recovery_rate = get_recovery_metrics(
                    policy_name,
                    condition_name
                )

                recovery_times.append(average_time)

                print(
                    f"{policy_name} | p={probability:.2f}, "
                    f"k={duration}: recovery time = {average_time}"
                )

            positions = [
                value - 0.4 + bar_width / 2 + i * bar_width
                for value in x
            ]

            ax.bar(
                positions,
                recovery_times,
                width=bar_width,
                label=model_cfg["label"]
            )

        ax.set_title(f"Freeze Duration k = {duration}")
        ax.set_xlabel("Freeze Probability (p)")
        ax.set_xticks(list(x))
        ax.set_xticklabels(
            [f"{p:.2f}" for p in freeze_probabilities]
        )
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Average Recovery Time (Simulation Steps)")

    fig.suptitle(
        "Average Team Recovery Time After Freeze Events",
        fontsize=16,
        y=0.97
    )

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        fontsize=10,
        frameon=True,
        bbox_to_anchor=(0.5, 0.02)
    )

    fig.tight_layout(rect=[0, 0.25, 1, 0.90])

    path = graphs_folder / "average_recovery_time.png"

    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

    print(f"Saved: {path}")

def plot_recovery_success_rate(
    models,
    freeze_durations,
    freeze_probabilities,
    graphs_folder
):
    """Graph 5: Compare recovery success rates across models."""

    fig, axes = plt.subplots(
        1,
        len(freeze_durations),
        figsize=(19, 8),
        sharey=True,
        squeeze=False
    )

    axes = axes.flatten()

    num_models = len(models)
    bar_width = 0.8 / num_models

    for ax, duration in zip(axes, freeze_durations):

        x = range(len(freeze_probabilities))

        for i, (policy_name, model_cfg) in enumerate(models.items()):

            recovery_rates = []

            for probability in freeze_probabilities:

                p_label = f"{probability:.2f}".replace(".", "")
                condition_name = f"freeze_p{p_label}_k{duration}"

                average_time, recovery_rate = get_recovery_metrics(
                    policy_name,
                    condition_name
                )

                recovery_rates.append(recovery_rate)

                print(
                    f"{policy_name} | p={probability:.2f}, "
                    f"k={duration}: recovery rate = {recovery_rate}"
                )

            positions = [
                value - 0.4 + bar_width / 2 + i * bar_width
                for value in x
            ]

            ax.bar(
                positions,
                recovery_rates,
                width=bar_width,
                label=model_cfg["label"]
            )

        ax.set_title(f"Freeze Duration k = {duration}")
        ax.set_xlabel("Freeze Probability (p)")
        ax.set_xticks(list(x))
        ax.set_xticklabels(
            [f"{p:.2f}" for p in freeze_probabilities]
        )
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Recovery Success Rate (%)")

    fig.suptitle(
        "Team Recovery Success Rate After Freeze Events",
        fontsize=16,
        y=0.97
    )

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        fontsize=10,
        frameon=True,
        bbox_to_anchor=(0.5, 0.02)
    )

    fig.tight_layout(rect=[0, 0.25, 1, 0.90])

    path = graphs_folder / "recovery_success_rate.png"

    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

    print(f"Saved: {path}")

def plot_results(conditions, models, freeze_durations, freeze_probabilities):
    """Generate all evaluation graphs."""

    graphs_folder = Path("evaluation_results") / "graphs"
    graphs_folder.mkdir(parents=True, exist_ok=True)

    # plot_no_freeze_comparison(
    #     models,
    #     graphs_folder
    # )

    # plot_freeze_probability_comparison(
    #     models,
    #     freeze_durations,
    #     freeze_probabilities,
    #     graphs_folder
    # )

    # plot_performance_degradation(
    #     models,
    #     freeze_durations,
    #     freeze_probabilities,
    #     graphs_folder
    # )


    plot_average_recovery_time(
        MODELS,
        FREEZE_DURATIONS,
        FREEZE_PROBABILITIES,
        graphs_folder
    )

    plot_recovery_success_rate(
        MODELS,
        FREEZE_DURATIONS,
        FREEZE_PROBABILITIES,
        graphs_folder
    )

def main():
    plot_results(CONDITIONS, MODELS, FREEZE_DURATIONS, FREEZE_PROBABILITIES)

if __name__ == "__main__":
    main()
