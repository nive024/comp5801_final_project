
import time
import torch

import evaluate_metrics as evaluation

from torchrl.envs.utils import ExplorationType, set_exploration_type



# Use only one simulation environment for visualization
evaluation.BATCH_ENVS = 1

# Select the model to watch
model_cfg = evaluation.MODELS["freeze_k8"]

# Load existing checkpoint with p = 0.30
checkpoint = evaluation.find_checkpoint(model_cfg["folder"])

policy, env = evaluation.load_policy_and_env(
    checkpoint,
    model_cfg,
    freeze_prob=0.10,
)


# Unwrap TorchRL wrappers to access the VMAS environment
base_env = env
while hasattr(base_env, "base_env"):
    base_env = base_env.base_env

vmas_env = base_env._env

# Reset simulation
td = env.reset()
# Right after td = env.reset():
vmas_env.world.gravity = torch.tensor([0.0, -0.05], device=vmas_env.device)
vmas_env.scenario.package._drag = 0.01



with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
    td = policy(td)

# Display initial state
vmas_env.render(mode="human", env_index=0)

max_steps = getattr(vmas_env, "max_steps", 200)

print("Watching MAPPO simulation...")
print("Close the rendering window to stop.")

try:
    for step in range(max_steps):

        # Get deterministic policy actions
        with torch.no_grad():
            td = policy(td)

        # Advance simulation
        td = env.step(td)
        vmas_env.render(mode="human", env_index=0)

        scenario = vmas_env.scenario

        action_key = ("agents", "action") if ("agents", "action") in td.keys(True) else "action"
        print("Actions:", td[action_key][0])
        print("Package vel:", scenario.package.state.vel[0], "Beam rot:", scenario.line.state.rot[0])

        done = td["next", "done"].any().item()

        # td = step_mdp(td)

        # Render first environment
        # vmas_env.render(mode="human", env_index=0)

        # Read freeze information
        # frozen_agent = vmas_env.scenario.frozen_agent[0].item()
        # remaining = vmas_env.scenario.freeze_steps_remaining[0].item()

        # if frozen_agent >= 0:
        #     print(
        #         f"Step {step + 1}: "
        #         f"Agent {frozen_agent} frozen, "
        #         f"{remaining} steps remaining"
        #     )

        # scenario = vmas_env.scenario

        package_pos = scenario.package.state.pos[0]
        beam_pos = scenario.line.state.pos[0]
        angle = scenario.line.state.rot[0, 0]

        relative = package_pos - beam_pos

        cos_a = torch.cos(angle)
        sin_a = torch.sin(angle)

        local_x = cos_a * relative[0] + sin_a * relative[1]
        local_y = -sin_a * relative[0] + cos_a * relative[1]

        print(
            f"Step {step}: along_beam={local_x.item():.4f}, "
            f"beam_rot={scenario.line.state.rot[0, 0].item():.4f}"
        )

        # print("Package velocity:", scenario.package.state.vel[0])
        # print("Beam angular velocity:", scenario.line.state.ang_vel[0])
        # print("Beam rotation:", scenario.line.state.rot[0])

        # print(
        #     f"Package relative to beam: "
        #     f"along={local_x.item():.4f}, "
        #     f"perpendicular={local_y.item():.4f}"
        # )

        # # Slow down visualization
        # time.sleep(0.04)

        # # Advance TensorDict
        next_td = td["next"]

        # done = next_td["done"].any().item()

        td = next_td

        # if done:
        #     print("Episode finished.")
        #     break

finally:
    env.close()
