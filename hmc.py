import torch
import math

from torchtyping import TensorType
from typing import Dict, Any, Callable, Tuple

def hmc_burn(energy_fn : Callable[[TensorType["chain", "param"]], TensorType["chain"]], n_chains : int, param : int, burn_in : int, n_leapfrog : int, step_size : float) -> TensorType["chain", "param"]:
    P = (2 * torch.rand(n_chains, param, device = "cuda") - 1)
    step_size = torch.tensor([step_size], device = "cuda")
    for s in range(burn_in):
        prior_energy, energy_grad = energy_fn(P, grad = True)
        prior_momentum = torch.randn_like(P)
        momentum = prior_momentum + step_size / 2 * energy_grad
        for l in range(n_leapfrog - 1):
            proposed_P = P + step_size * momentum if l == 0 else proposed_P + step_size * momentum
            _, energy_grad = energy_fn(proposed_P, grad = True)
            momentum = momentum + step_size * energy_grad
        #
        if n_leapfrog == 1:
            proposed_P = P
        proposed_P = proposed_P + step_size * momentum
        energy, energy_grad = energy_fn(proposed_P, grad = True)
        momentum = momentum + step_size / 2 * energy_grad

        H_old = (prior_momentum**2).sum(dim = 1)/2 - prior_energy
        H_new = (momentum**2).sum(dim = 1)/2 - energy
        alpha = torch.minimum(torch.ones_like(H_new), (H_old-H_new).exp())
        U = torch.rand_like(alpha)
        condition = U < alpha

        P = torch.where(condition.unsqueeze(1), proposed_P, P)
    #
    return P
#

def hmc_step(energy_fn : Callable[[TensorType["chain", "param"]], TensorType["chain"]], chains : TensorType["chain", "param"], n_steps : int, n_leapfrog : int, step_size : float) -> TensorType["chain", "param"]:
    P = chains.clone()
    step_size = torch.tensor([step_size], device = "cuda")
    advanced_chains = []
    for s in range(n_steps):
        prior_energy, energy_grad = energy_fn(P, grad = True)
        prior_momentum = torch.randn_like(P)
        momentum = prior_momentum + step_size / 2 * energy_grad
        for l in range(n_leapfrog - 1):
            proposed_P = P + step_size * momentum if l == 0 else proposed_P + step_size * momentum
            _, energy_grad = energy_fn(proposed_P, grad = True)
            momentum = momentum + step_size * energy_grad
        #
        if n_leapfrog == 1:
            proposed_P = P
        proposed_P = proposed_P + step_size * momentum
        energy, energy_grad = energy_fn(proposed_P, grad = True)
        momentum = momentum + step_size / 2 * energy_grad

        H_old = (prior_momentum**2).sum(dim = 1)/2 - prior_energy
        H_new = (momentum**2).sum(dim = 1)/2 - energy
        alpha = torch.minimum(torch.ones_like(H_new), (H_old-H_new).exp())
        U = torch.rand_like(alpha)
        condition = U < alpha

        P = torch.where(condition.unsqueeze(1), proposed_P, P)
        advanced_chains.append(P)
    #
    return torch.stack(advanced_chains, dim = 1)
#