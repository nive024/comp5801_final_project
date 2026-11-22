
import copy
import torch

from vmas.scenarios.balance import Scenario as BalanceScenario
from benchmarl.environments.vmas.common import VmasClass
from torchrl.envs.libs.vmas import VmasEnv


class FreezeBalanceScenario(BalanceScenario):

    def __init__(self, freeze_probability=0.10, freeze_duration=5):
        super().__init__()

        self.freeze_probability = freeze_probability
        self.freeze_duration = freeze_duration

        self.frozen_agent = None
        self.freeze_steps_remaining = None

    def make_world(self, batch_dim, device, **kwargs):

        # Create the original VMAS Balance world
        world = super().make_world(batch_dim, device, **kwargs)

        # Maintain a separate freeze state for each parallel environment
        self.frozen_agent = torch.full(
            (batch_dim,),
            -1,
            dtype=torch.long,
            device=device
        )

        self.freeze_steps_remaining = torch.zeros(
            batch_dim,
            dtype=torch.long,
            device=device
        )

        self.last_frozen_action_norm = torch.full(
            (batch_dim,),
            float("nan"),
            device=device
        )

        return world

    def reset_world_at(self, env_index=None):

        # Preserve the original Balance reset behaviour
        super().reset_world_at(env_index)

        # Reset freeze state when an episode resets
        if env_index is None:
            self.frozen_agent.fill_(-1)
            self.freeze_steps_remaining.zero_()
        else:
            self.frozen_agent[env_index] = -1
            self.freeze_steps_remaining[env_index] = 0

    def process_action(self, agent):

        # Schedule new events only once per simulation step,
        # when processing the first agent.
        if agent is self.world.agents[0]:
            self.last_frozen_action_norm.fill_(float("nan"))

            # Environments without an active freeze can start a new event
            available = self.freeze_steps_remaining == 0

            # tensor of values from [0, 1) for each parallel environment]
            random_values = torch.rand(
                self.world.batch_dim,
                device=self.world.device
            )

            #if no freeze is active, and the random value is less than the freeze probability, then a new freeze event occurs
            new_events = available & (
                random_values < self.freeze_probability
            )

            #Generate a random agent index for each parallel environment
            selected_agents = torch.randint(
                low=0,
                high=self.n_agents,
                size=(self.world.batch_dim,),
                device=self.world.device
            )

            #select the agent from selected agents when new_events is True, otherwise keep the previous frozen agent
            self.frozen_agent = torch.where( 
                new_events,
                selected_agents,
                self.frozen_agent
            )

            self.freeze_steps_remaining = torch.where( #if new_events is True, set freeze_steps_remaining to freeze_duration, otherwise keep the previous value
                new_events,
                torch.full_like( #creates a tensor with the same shape and device as self.freeze_steps_remaining, filled with self.freeze_duration
                    self.freeze_steps_remaining,
                    self.freeze_duration
                ),
                self.freeze_steps_remaining
            )

        # Identify the index of the current agent
        agent_index = self.world.agents.index(agent)

        # Determine which parallel environments have this agent frozen
        freeze_mask = (
            (self.frozen_agent == agent_index)
            & (self.freeze_steps_remaining > 0)
        )

        # Override the selected agent's control input with zero
        if agent.action.u is not None:

            overridden_action = torch.where(
                freeze_mask.unsqueeze(-1), #add an extra dimension to freeze_mask to match the shape of agent.action.u
                torch.zeros_like(agent.action.u), #where freeze_mask is True, set agent.action.u to zero
                agent.action.u #otherwise keep original action value
            )

            #Record action magnitude for frozen agents
            action_norm = overridden_action.norm(dim=-1)

            self.last_frozen_action_norm = torch.where(
                freeze_mask,
                action_norm,
                self.last_frozen_action_norm
            )

            agent.action.u = overridden_action


        # Decrease the freeze duration after all agents
        # have had their actions processed for this step.
        if agent is self.world.agents[-1]:

            self.freeze_steps_remaining = torch.clamp(
                self.freeze_steps_remaining - 1,
                min=0
            )

            # Clear the selected agent once the freeze ends
            ended = self.freeze_steps_remaining == 0

            self.frozen_agent = torch.where(
                ended,
                torch.full_like(self.frozen_agent, -1),
                self.frozen_agent
            )


class FreezeBalanceTask(VmasClass):

    def get_env_fun(
        self,
        num_envs,
        continuous_actions,
        seed,
        device
    ):

        config = copy.deepcopy(self.config)

        # Remove custom parameters before passing the remaining
        # configuration to the original VMAS environment.
        freeze_probability = config.pop(
            "freeze_probability",
            0.0
        )

        freeze_duration = config.pop(
            "freeze_duration",
            5
        )

        # Return a function that creates the custom VMAS environment
        return lambda: VmasEnv(
            scenario=FreezeBalanceScenario(
                freeze_probability=freeze_probability,
                freeze_duration=freeze_duration
            ),
            num_envs=num_envs,
            continuous_actions=continuous_actions,
            seed=seed,
            device=device,
            categorical_actions=True,
            clamp_actions=True,
            **config
        )
