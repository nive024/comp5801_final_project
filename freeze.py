import copy
import torch

from vmas.scenarios.balance import Scenario as BalanceScenario
from benchmarl.environments.vmas.common import VmasClass
from torchrl.envs.libs.vmas import VmasEnv


class FreezeBalanceScenario(BalanceScenario):

    def __init__(
        self,
        freeze_probability=0.10,
        freeze_duration=5,
        use_teammate_obs=False,
        oracle_freeze_flag=False,
    ):
        super().__init__()

        self.freeze_probability = freeze_probability
        self.freeze_duration = freeze_duration
        self.frozen_agent = None
        self.freeze_steps_remaining = None
        self.use_teammate_obs = use_teammate_obs
        self.oracle_freeze_flag = oracle_freeze_flag

    def make_world(self, batch_dim, device, **kwargs):
        world = super().make_world(batch_dim, device, **kwargs)

        self.frozen_agent = torch.full(
            (batch_dim,),
            -1,
            dtype=torch.long,
            device=device,
        )

        self.freeze_steps_remaining = torch.zeros(
            batch_dim,
            dtype=torch.long,
            device=device,
        )

        self.last_frozen_action_norm = torch.full(
            (batch_dim,),
            float("nan"),
            device=device,
        )

        return world

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)

        if env_index is None:
            self.frozen_agent.fill_(-1)
            self.freeze_steps_remaining.zero_()
        else:
            self.frozen_agent[env_index] = -1
            self.freeze_steps_remaining[env_index] = 0

    def process_action(self, agent):
        if agent is self.world.agents[0]:
            self.last_frozen_action_norm.fill_(float("nan"))

            available = self.freeze_steps_remaining == 0

            random_values = torch.rand(
                self.world.batch_dim,
                device=self.world.device,
            )

            new_events = available & (random_values < self.freeze_probability)

            selected_agents = torch.randint(
                low=0,
                high=len(self.world.agents),
                size=(self.world.batch_dim,),
                device=self.world.device,
            )

            self.frozen_agent = torch.where(
                new_events,
                selected_agents,
                self.frozen_agent,
            )

            self.freeze_steps_remaining = torch.where(
                new_events,
                torch.full_like(
                    self.freeze_steps_remaining,
                    self.freeze_duration,
                ),
                self.freeze_steps_remaining,
            )

        agent_index = self.world.agents.index(agent)

        freeze_mask = (
            (self.frozen_agent == agent_index)
            & (self.freeze_steps_remaining > 0)
        )

        if agent.action.u is not None:
            overridden_action = torch.where(
                freeze_mask.unsqueeze(-1),
                torch.zeros_like(agent.action.u),
                agent.action.u,
            )

            action_norm = overridden_action.norm(dim=-1)

            self.last_frozen_action_norm = torch.where(
                freeze_mask,
                action_norm,
                self.last_frozen_action_norm,
            )

            agent.action.u = overridden_action

        if agent is self.world.agents[-1]:
            self.freeze_steps_remaining = torch.clamp(
                self.freeze_steps_remaining - 1,
                min=0,
            )

            ended = self.freeze_steps_remaining == 0

            self.frozen_agent = torch.where(
                ended,
                torch.full_like(self.frozen_agent, -1),
                self.frozen_agent,
            )

        super().process_action(agent)

    def info(self, agent):
        info_dict = super().info(agent)
        tilt_angle = torch.abs(self.package.state.rot.squeeze(-1))
        info_dict["balance_error"] = tilt_angle
        info_dict["is_frozen"] = (self.freeze_steps_remaining > 0).float()
        return info_dict

    def observation(self, agent):
        base_obs = super().observation(agent)

        if not self.use_teammate_obs:
            return base_obs

        agent_index = self.world.agents.index(agent)
        teammate_features = []

        for j, other in enumerate(self.world.agents):
            if j == agent_index:
                continue

            rel_pos = other.state.pos - agent.state.pos
            rel_vel = other.state.vel - agent.state.vel
            teammate_features.append(torch.cat([rel_pos, rel_vel], dim=-1))

        # Mean-pool teammate relative positions & velocities (shape: batch_dim x 4)
        anonymous_team_summary = torch.stack(teammate_features, dim=1).mean(dim=1)

        if self.oracle_freeze_flag:
            # 1. Whether THIS agent is currently frozen (0.0 or 1.0)
            self_is_frozen = (
                (self.frozen_agent == agent_index) & (self.freeze_steps_remaining > 0)
            ).float().unsqueeze(-1)

            # 2. Fraction of teammates currently frozen (0.0 or 1/(N-1))
            n_teammates = len(self.world.agents) - 1
            any_teammate_frozen = (
                (self.frozen_agent != -1)
                & (self.frozen_agent != agent_index)
                & (self.freeze_steps_remaining > 0)
            ).float().unsqueeze(-1) / n_teammates

            return torch.cat(
                [base_obs, anonymous_team_summary, self_is_frozen, any_teammate_frozen],
                dim=-1,
            )

        return torch.cat([base_obs, anonymous_team_summary], dim=-1)


class FreezeBalanceTask(VmasClass):

    def get_env_fun(self, num_envs, continuous_actions, seed, device):
        config = copy.deepcopy(self.config)

        freeze_probability = config.pop("freeze_probability", 0.0)
        freeze_duration = config.pop("freeze_duration", 5)
        use_teammate_obs = config.pop("use_teammate_obs", False)
        oracle_freeze_flag = config.pop("oracle_freeze_flag", False)

        return lambda: VmasEnv(
            scenario=FreezeBalanceScenario(
                freeze_probability=freeze_probability,
                freeze_duration=freeze_duration,
                use_teammate_obs=use_teammate_obs,
                oracle_freeze_flag=oracle_freeze_flag,
            ),
            num_envs=num_envs,
            continuous_actions=continuous_actions,
            seed=seed,
            device=device,
            categorical_actions=True,
            clamp_actions=True,
            **config,
        )