import torch
from vmas import make_env

from freeze import FreezeBalanceScenario

#force freeze event whenever one is eligble
scenario = FreezeBalanceScenario(
    freeze_probability=1.0,
    freeze_duration=3
)

env = make_env(
    scenario=scenario,
    num_envs=4,
    device="cpu",
    continuous_actions=True,
    wrapper=None,
    seed=0,
    n_agents=4
)

env.reset()

#run simulation steps
for step in range(1,8):
    actions = []

    for agent in env.agents:
        action = env.get_random_action(agent)
        actions.append(torch.ones_like(action))

    env.step(actions)
    print(
        "Frozen action norms:",
        scenario.last_frozen_action_norm.tolist()
    )
    print(f"\nStep {step}")
    print("Frozen agents:", scenario.frozen_agent.tolist())
    print("Steps remaining:", scenario.freeze_steps_remaining.tolist())
    print()

