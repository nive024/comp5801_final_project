
import time
import torch
import numpy as np
import random

import evaluate_metrics as evaluation

from torchrl.envs.utils import ExplorationType, set_exploration_type



# Use only one simulation environment for visualization
evaluation.BATCH_ENVS = 1

# Select the model to watch
model_cfg = evaluation.MODELS["freeze_oracle_obs_k8"]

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

#change the seed so its always different
seed = int(time.time() * 1000) % (2**32 - 1)
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
if hasattr(env, "set_seed"):
    env.set_seed(seed)

td = env.reset()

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
    for episode in range (7):
        
        for step in range(max_steps):

            # Get deterministic policy actions
            with torch.no_grad():
                td = policy(td)

            # Advance simulation
            td = env.step(td)
            vmas_env.render(mode="human", env_index=0)

            scenario = vmas_env.scenario

            done = td["next", "done"].any().item()

            next_td = td["next"]


            td = next_td

        td = env.reset()

finally:
    env.close()
