"""External Sampling MCCFR with a pluggable chance sampler.

Subclasses OpenSpiel's ExternalSamplingSolver. Only the chance branch of the
recursion changes; decision nodes, regret matching and averaging follow the
upstream implementation.
"""

from typing import Optional

import numpy as np
from open_spiel.python.algorithms import mccfr
from open_spiel.python.algorithms.external_sampling_mccfr import (
    AverageType,
    ExternalSamplingSolver,
)

from .samplers import ChanceSampler, make_sampler


class CCSExternalSamplingSolver(ExternalSamplingSolver):
    """External Sampling MCCFR whose chance draws come from ``chance_sampler``.

    Args:
        game: an OpenSpiel game.
        chance_sampler: a ChanceSampler; defaults to CCS.
        reset_per_iteration: draw fresh phases at the start of every iteration
            (ablation variant; the default persistent sampler never resets).
    """

    def __init__(self, game, chance_sampler: Optional[ChanceSampler] = None,
                 average_type=AverageType.SIMPLE,
                 reset_per_iteration: bool = False):
        super().__init__(game, average_type=average_type)
        self._chance_sampler = chance_sampler or make_sampler("ccs")
        self._reset_per_iteration = reset_per_iteration
        self.node_touches = 0  # nodes visited, used as the compute budget

    def iteration(self):
        if self._reset_per_iteration:
            self._chance_sampler.reset()
        return super().iteration()

    def _update_regrets(self, state, player):
        self.node_touches += 1
        if state.is_terminal():
            return state.player_return(player)

        if state.is_chance_node():
            outcomes, probs = zip(*state.chance_outcomes())
            key = state.history_str()  # concrete chance node
            idx = self._chance_sampler.sample_index(key, probs)
            return self._update_regrets(state.child(outcomes[idx]), player)

        cur_player = state.current_player()
        info_state_key = state.information_state_string(cur_player)
        legal_actions = state.legal_actions()
        num_legal_actions = len(legal_actions)
        infostate_info = self._lookup_infostate_info(info_state_key,
                                                     num_legal_actions)
        policy = self._regret_matching(infostate_info[mccfr.REGRET_INDEX],
                                       num_legal_actions)

        value = 0
        child_values = np.zeros(num_legal_actions, dtype=np.float64)
        if cur_player != player:
            action_idx = np.random.choice(np.arange(num_legal_actions), p=policy)
            value = self._update_regrets(
                state.child(legal_actions[action_idx]), player)
        else:
            for action_idx in range(num_legal_actions):
                child_values[action_idx] = self._update_regrets(
                    state.child(legal_actions[action_idx]), player)
                value += policy[action_idx] * child_values[action_idx]

        if cur_player == player:
            for action_idx in range(num_legal_actions):
                self._add_regret(info_state_key, action_idx,
                                 child_values[action_idx] - value)
        if self._average_type == AverageType.SIMPLE and cur_player == (
                player + 1) % self._num_players:
            for action_idx in range(num_legal_actions):
                self._add_avstrat(info_state_key, action_idx, policy[action_idx])
        return value


__all__ = ["CCSExternalSamplingSolver"]
