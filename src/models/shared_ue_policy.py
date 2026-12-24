#!/usr/bin/env python3

"""
Actor-critic policy for the multi-UE environment with weights shared across UEs.

A flat MLP must learn the same scheduling rule separately for every UE. Here one
network scores the actions of each UE from its own features, the cell features and a
summary of all UEs, so every UE contributes training data to the same weights.

Author: Rajib Dash
"""

from __future__ import annotations

from typing import Any, Tuple

import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn


class SharedUENetwork(nn.Module):
    """Map the flat multi-UE observation to action logits and a critic embedding."""

    def __init__(
        self,
        num_ues: int,
        per_ue_dim: int,
        cell_dim: int,
        per_ue_logits: int,
        cell_logits: int,
        hidden: int,
    ) -> None:
        """`per_ue_logits` and `cell_logits` are the summed sizes of the action heads."""
        super().__init__()
        self.num_ues = num_ues
        self.per_ue_dim = per_ue_dim
        # Interface expected by ActorCriticPolicy
        self.latent_dim_pi = num_ues * per_ue_logits + cell_logits
        self.latent_dim_vf = hidden

        def mlp(inputs: int, outputs: int) -> nn.Sequential:
            """Two-layer output head."""
            return nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, outputs))

        # Actor: encode each UE, then score its actions and those of the cell.
        self.actor_embed = nn.Sequential(nn.Linear(per_ue_dim, hidden), nn.Tanh())
        self.ue_head = mlp(per_ue_dim + cell_dim + hidden, per_ue_logits)
        self.cell_head = mlp(cell_dim + hidden, cell_logits)
        # The critic has its own encoder so that value errors do not disturb the actor.
        self.critic_embed = nn.Sequential(nn.Linear(per_ue_dim, hidden), nn.Tanh())
        self.critic = nn.Sequential(nn.Linear(cell_dim + hidden, hidden), nn.Tanh())
        # Near-zero output weights start the policy close to uniform.
        for head in (self.ue_head, self.cell_head):
            nn.init.orthogonal_(head[-1].weight, 0.01)
            nn.init.zeros_(head[-1].bias)

    def _split(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Split (B, K*F + C) into per-UE (B, K, F) and cell (B, C) features."""
        cut = self.num_ues * self.per_ue_dim
        return obs[:, :cut].reshape(-1, self.num_ues, self.per_ue_dim), obs[:, cut:]

    def forward_actor(self, obs: torch.Tensor) -> torch.Tensor:
        """Return the logits in the order of the environment's MultiDiscrete action."""
        ues, cell = self._split(obs)
        # Averaging over the UEs gives a fixed-size summary that ignores their order.
        context = torch.cat([cell, self.actor_embed(ues).mean(dim=1)], dim=1)
        # Every UE sees its own features plus the same cell-wide context.
        per_ue_context = context.unsqueeze(1).expand(-1, self.num_ues, -1)
        ue_logits = self.ue_head(torch.cat([ues, per_ue_context], dim=2))
        # All UE logits first, then the two cell heads, as in the action space.
        return torch.cat([ue_logits.flatten(1), self.cell_head(context)], dim=1)

    def forward_critic(self, obs: torch.Tensor) -> torch.Tensor:
        """Return the critic embedding of the whole cell."""
        ues, cell = self._split(obs)
        return self.critic(torch.cat([cell, self.critic_embed(ues).mean(dim=1)], dim=1))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, critic embedding)."""
        return self.forward_actor(obs), self.forward_critic(obs)


class SharedUEPolicy(ActorCriticPolicy):
    """
    Stable-Baselines3 policy built on `SharedUENetwork`.

    Use it with ``norm_obs: false``: per-column normalization would treat the same
    feature differently for each UE and erase constant ones such as the priority.
    """

    def __init__(
        self, *args: Any, num_ues: int, per_ue_dim: int, hidden: int = 128, **kwargs: Any
    ) -> None:
        """`num_ues` and `per_ue_dim` describe the layout of the observation."""
        # Set before super().__init__(), which already builds the network.
        self._num_ues = num_ues
        self._per_ue_dim = per_ue_dim
        self._hidden = hidden
        # Orthogonal re-initialization by SB3 would undo the near-uniform start.
        kwargs["ortho_init"] = False
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        """Replace the default MLP by the shared network."""
        nvec = self.action_space.nvec
        heads = (len(nvec) - 2) // self._num_ues  # The last two actions belong to the cell
        self.mlp_extractor = SharedUENetwork(
            num_ues=self._num_ues,
            per_ue_dim=self._per_ue_dim,
            cell_dim=self.features_dim - self._num_ues * self._per_ue_dim,
            per_ue_logits=int(nvec[:heads].sum()),
            cell_logits=int(nvec[-2:].sum()),
            hidden=self._hidden,
        )

    def _build(self, lr_schedule: Any) -> None:
        """Build the policy; the shared network already outputs the final logits."""
        super()._build(lr_schedule)
        # SB3 would add a dense layer here that mixes the UEs again.
        self.action_net = nn.Identity()
        # Recreate the optimizer, because it still refers to the removed layer.
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def _get_constructor_parameters(self) -> dict:
        """Add the layout arguments so that a saved policy can be rebuilt."""
        data = super()._get_constructor_parameters()
        data.update(num_ues=self._num_ues, per_ue_dim=self._per_ue_dim, hidden=self._hidden)
        return data
