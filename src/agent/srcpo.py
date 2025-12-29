_# src/agent/srcpo.py

import torch
import torch.optim as optim

class SRCPO:
    """
    Spectral-Risk-Constrained Policy Optimization (SRCPO) Safety Layer.

    This class wraps a base agent (e.g., CSAC) and enforces safety constraints
    on its policy updates using a bilevel optimization approach based on
    spectral risk measures.
    """

    def __init__(self, agent, config):
        self.agent = agent
        self.config = config
        self.risk_level = config["risk_level"]  # Alpha for CVaR

        # Lagrangian multiplier for the safety constraint
        self.log_lambda = torch.zeros(1, requires_grad=True)
        self.lambda_optimizer = optim.Adam([self.log_lambda], lr=config["lambda_lr"])

    def select_action(self, state):
        """Selects an action using the base agent's policy."""
        return self.agent.select_action(state)

    def update(self, replay_buffer, batch_size):
        """
        Performs a safety-constrained update of the agent's policy.

        This involves a bilevel optimization:
        1. Inner loop: Update the critic to estimate the cost.
        2. Outer loop: Update the actor to maximize reward while satisfying the
           safety constraint, and update the Lagrangian multiplier.
        """
        state, action, next_state, reward, cost, not_done = replay_buffer.sample_with_cost(batch_size)

        # --- 1. Update the Critic (Inner Loop) ---
        # This part is handled by the base agent's update method, which we will call later.
        # We first need to compute the cost-related terms.

        with torch.no_grad():
            _, _, next_action_dist = self.agent.actor(next_state)
            next_action = next_action_dist.sample()
            target_cost_q1, target_cost_q2 = self.agent.critic_cost(next_state, next_action)
            target_cost_q = torch.min(target_cost_q1, target_cost_q2)
            target_cost = cost + (not_done * self.agent.gamma * target_cost_q)

        current_cost_q1, current_cost_q2 = self.agent.critic_cost(state, action)
        critic_cost_loss = torch.nn.functional.mse_loss(current_cost_q1, target_cost) + \
                           torch.nn.functional.mse_loss(current_cost_q2, target_cost)

        self.agent.critic_cost_optimizer.zero_grad()
        critic_cost_loss.backward()
        self.agent.critic_cost_optimizer.step()

        # --- 2. Update the Actor and Lambda (Outer Loop) ---
        # First, run the standard agent update to get the unconstrained actor loss
        self.agent.update(replay_buffer, batch_size)

        # Now, compute the safety-related components
        pi, log_pi, _ = self.agent.actor.sample(state)
        q_cost1, q_cost2 = self.agent.critic_cost(state, pi)
        q_cost = torch.min(q_cost1, q_cost2)

        # Calculate the CVaR of the cost
        cvar_cost = self._calculate_cvar(q_cost)

        # Lagrangian dual function
        lambda_val = self.log_lambda.exp()
        lambda_loss = - (cvar_cost - self.config["cost_limit"]).mean() * lambda_val.detach()
        
        # Update lambda
        self.lambda_optimizer.zero_grad()
        lambda_loss.backward()
        self.lambda_optimizer.step()

        # Update the actor with the safety constraint
        actor_loss = self.agent.get_last_actor_loss() # Assumes agent stores this
        constrained_actor_loss = actor_loss + lambda_val * cvar_cost

        self.agent.actor_optimizer.zero_grad()
        constrained_actor_loss.backward()
        self.agent.actor_optimizer.step()

        # Update target networks (already done in agent.update)

    def _calculate_cvar(self, values):
        """Calculates the Conditional Value at Risk (CVaR)."""
        # Sort values in ascending order
        sorted_values, _ = torch.sort(values, dim=0)
        # Get the index for the alpha-quantile (VaR)
        var_index = int(self.risk_level * len(sorted_values))
        # CVaR is the mean of the values exceeding the VaR
        cvar = sorted_values[var_index:].mean()
        return cvar

    def save(self, path):
        self.agent.save(path)
        torch.save(self.log_lambda, f"{path}_lambda.pt")

    def load(self, path):
        self.agent.load(path)
        self.log_lambda = torch.load(f"{path}_lambda.pt")
