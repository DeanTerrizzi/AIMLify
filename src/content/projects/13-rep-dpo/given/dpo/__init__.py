"""Tuning a toy language model on preferences: a reward model and reinforcement learning, then DPO and IPO."""
from .dpo import dpo_loss, implied_reward, ipo_loss, train_dpo, train_ipo
from .policy import expected_reward, kl, objective, optimal_policy, policy_gradient, tv_distance
from .preferences import agreement, fit_reward_model, preference_loss, tally
from .world import World, log_softmax, sigmoid
