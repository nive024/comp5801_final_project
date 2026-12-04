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

        # Metric trackers 
        self.ep_tilt_sum = torch.zeros(batch_dim, device=device)
        self.ep_steps = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.ep_spacing_sum = torch.zeros(batch_dim, device=device)

        # Recovery time tracking:
        self.steps_since_freeze_end = torch.full((batch_dim,), -1, dtype=torch.long, device=device)
        self.recovery_times_sum = torch.zeros(batch_dim, device=device)
        self.recovery_events_count = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.prev_freeze_active = torch.zeros(batch_dim, dtype=torch.bool, device=device)

        # Track whether episode ended via floor drop or reached goal
        self.ep_dropped = torch.zeros(batch_dim, dtype=torch.bool, device=device)
        self.ep_succeeded = torch.zeros(batch_dim, dtype=torch.bool, device=device)

        # Add snapshot buffers
        self.last_ep_tilt_sum = torch.zeros(batch_dim, device=device)
        self.last_ep_steps = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.last_ep_spacing_sum = torch.zeros(batch_dim, device=device)
        self.last_recovery_times_sum = torch.zeros(batch_dim, device=device)
        self.last_recovery_events_count = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.last_ep_dropped = torch.zeros(batch_dim, dtype=torch.bool, device=device)
        self.last_ep_succeeded = torch.zeros(batch_dim, dtype=torch.bool, device=device)

        return world

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)

        if env_index is None:
            self.last_ep_tilt_sum.copy_(self.ep_tilt_sum)
            self.last_ep_steps.copy_(self.ep_steps)
            self.last_ep_spacing_sum.copy_(self.ep_spacing_sum)
            self.last_recovery_times_sum.copy_(self.recovery_times_sum)
            self.last_recovery_events_count.copy_(self.recovery_events_count)
            self.last_ep_dropped.copy_(self.ep_dropped)
            self.last_ep_succeeded.copy_(self.ep_succeeded)
            self.frozen_agent.fill_(-1)
            self.freeze_steps_remaining.zero_()
            self.ep_tilt_sum.zero_()
            self.ep_steps.zero_()
            self.ep_spacing_sum.zero_()
            self.steps_since_freeze_end.fill_(-1)
            self.recovery_times_sum.zero_()
            self.recovery_events_count.zero_()
            self.prev_freeze_active.zero_()
            self.ep_dropped.zero_()
            self.ep_succeeded.zero_()
        else:
            self.last_ep_tilt_sum[env_index] = self.ep_tilt_sum[env_index]
            self.last_ep_steps[env_index] = self.ep_steps[env_index]
            self.last_ep_spacing_sum[env_index] = self.ep_spacing_sum[env_index]
            self.last_recovery_times_sum[env_index] = self.recovery_times_sum[env_index]
            self.last_recovery_events_count[env_index] = self.recovery_events_count[env_index]
            self.last_ep_dropped[env_index] = self.ep_dropped[env_index]
            self.last_ep_succeeded[env_index] = self.ep_succeeded[env_index]
            self.frozen_agent[env_index] = -1
            self.freeze_steps_remaining[env_index] = 0
            self.ep_tilt_sum[env_index] = 0.0
            self.ep_steps[env_index] = 0
            self.ep_spacing_sum[env_index] = 0.0
            self.steps_since_freeze_end[env_index] = -1
            self.recovery_times_sum[env_index] = 0.0
            self.recovery_events_count[env_index] = 0
            self.prev_freeze_active[env_index] = False
            self.ep_dropped[env_index] = False
            self.ep_succeeded[env_index] = False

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

            beam_rot = None
            for val in self.__dict__.values():
                if hasattr(val, "state") and hasattr(val.state, "rot") and val is not self.package:
                    beam_rot = torch.abs(val.state.rot.squeeze(-1))
                    break
            if beam_rot is None:
                # Compute actual beam tilt angle directly from agent vertical spread
                ys = torch.stack([a.state.pos[:, 1] for a in self.world.agents], dim=1)
                xs = torch.stack([a.state.pos[:, 0] for a in self.world.agents], dim=1)
                tilt_angle = torch.abs(
                    torch.atan2(
                        ys.max(dim=1).values - ys.min(dim=1).values,
                        torch.clamp(xs.max(dim=1).values - xs.min(dim=1).values, min=1e-3),
                    )
                )
            tilt_angle = beam_rot
            self.ep_tilt_sum += tilt_angle
            self.ep_steps += 1

            xs = torch.stack([a.state.pos[:, 0] for a in self.world.agents], dim=1)
            pairwise_dx = torch.abs(xs.unsqueeze(2) - xs.unsqueeze(1))
            n = len(self.world.agents)
            self.ep_spacing_sum += pairwise_dx.sum(dim=(1, 2)) / (n * (n - 1))

            freeze_active = self.freeze_steps_remaining > 0
            just_ended = self.prev_freeze_active & (~freeze_active)

            self.steps_since_freeze_end = torch.where(
                just_ended,
                torch.zeros_like(self.steps_since_freeze_end),
                self.steps_since_freeze_end,
            )
            self.steps_since_freeze_end = torch.where(
                freeze_active,
                torch.full_like(self.steps_since_freeze_end, -1),
                self.steps_since_freeze_end,
            )

            waiting_recovery = self.steps_since_freeze_end >= 0
            recovered_now = waiting_recovery & (tilt_angle < 0.05)

            self.recovery_times_sum += torch.where(
                recovered_now,
                (self.steps_since_freeze_end + 1).float(),
                torch.zeros_like(self.recovery_times_sum),
            )
            self.recovery_events_count += recovered_now.long()

            self.steps_since_freeze_end = torch.where(
                recovered_now,
                torch.full_like(self.steps_since_freeze_end, -1),
                torch.where(
                    waiting_recovery,
                    self.steps_since_freeze_end + 1,
                    self.steps_since_freeze_end,
                ),
            )
            self.prev_freeze_active = freeze_active

            if hasattr(self, "on_goal"):
                self.ep_succeeded = self.ep_succeeded | self.on_goal

            if hasattr(self, "floor"):
                pkg_hit_floor = self.world.is_overlapping(self.package, self.floor)
                bar = getattr(self, "beam", getattr(self, "line", None))
                beam_hit_floor = self.world.is_overlapping(bar, self.floor) if bar is not None else False
                self.ep_dropped = self.ep_dropped | pkg_hit_floor | beam_hit_floor

        super().process_action(agent)

    def info(self, agent):
        info_dict = super().info(agent)

        if agent is self.world.agents[0]:
            # 1. Balance error: absolute tilt angle |theta_t| (in radians)
            tilt_angle = torch.abs(self.package.state.rot.squeeze(-1))
            self.ep_tilt_sum += tilt_angle
            self.ep_steps += 1

            # 2. Robot spacing: average pairwise horizontal distance |x_i - x_j|
            xs = torch.stack([a.state.pos[:, 0] for a in self.world.agents], dim=1)  # (batch, N)
            pairwise_dx = torch.abs(xs.unsqueeze(2) - xs.unsqueeze(1))  # (batch, N, N)
            n = len(self.world.agents)
            mean_spacing = pairwise_dx.sum(dim=(1, 2)) / (n * (n - 1))
            self.ep_spacing_sum += mean_spacing

            # 3. Concrete recovery time: steps after freeze ends until |theta_t| < 0.1 rad
            freeze_active = self.freeze_steps_remaining > 0
            just_ended = self.prev_freeze_active & (~freeze_active)

            # Start counting recovery steps on the step a freeze ends
            self.steps_since_freeze_end = torch.where(
                just_ended,
                torch.zeros_like(self.steps_since_freeze_end),
                self.steps_since_freeze_end,
            )
            # If a new freeze starts before previous recovery finished, cancel old timer
            self.steps_since_freeze_end = torch.where(
                freeze_active,
                torch.full_like(self.steps_since_freeze_end, -1),
                self.steps_since_freeze_end,
            )

            waiting_recovery = self.steps_since_freeze_end >= 0
            recovered_now = waiting_recovery & (tilt_angle < 0.1)

            self.recovery_times_sum += torch.where(
                recovered_now,
                self.steps_since_freeze_end.float(),
                torch.zeros_like(self.recovery_times_sum),
            )
            self.recovery_events_count += recovered_now.long()

            # Stop timer for recovered envs; increment timer for unrecovered envs
            self.steps_since_freeze_end = torch.where(
                recovered_now,
                torch.full_like(self.steps_since_freeze_end, -1),
                torch.where(
                    waiting_recovery,
                    self.steps_since_freeze_end + 1,
                    self.steps_since_freeze_end,
                ),
            )
            self.prev_freeze_active = freeze_active

            if hasattr(self, "on_goal"):
                self.ep_succeeded = self.ep_succeeded | self.on_goal

            # Check if package or beam touched the floor (y <= floor height / collision)
            if hasattr(self, "floor"):
                pkg_hit_floor = self.world.is_overlapping(self.package, self.floor)
                beam_hit_floor = self.world.is_overlapping(self.beam, self.floor) if hasattr(self, "beam") else False
                self.ep_dropped = self.ep_dropped | pkg_hit_floor | beam_hit_floor

        info_dict["balance_error"] = torch.abs(self.package.state.rot.squeeze(-1))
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

        anonymous_team_summary = torch.stack(teammate_features, dim=1).mean(dim=1)

        if self.oracle_freeze_flag:
            self_is_frozen = (
                (self.frozen_agent == agent_index) & (self.freeze_steps_remaining > 0)
            ).float().unsqueeze(-1)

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