import torch

from torchtyping import TensorType
from typing import Dict, Any, Callable, Tuple

def hmc(energy_fn : Callable[[TensorType["chain", "param"]], TensorType["chain"]], n_chains : int, param : int, burn_in : int, n_steps : int, n_leapfrog : int = 6, step_size = 0.01, retain_chains : bool = False) -> TensorType["chain", "param"]:
    P = (2 * torch.rand(n_chains, param, device = "cuda") - 1)
    step_size = torch.tensor([step_size], device = "cuda")
    chains = []
    for s in range(n_steps + burn_in):
        prior_energy, energy_grad = energy_fn(P, grad = True)
        prior_momentum = torch.randn_like(P)
        momentum = prior_momentum + step_size / 2 * energy_grad
        path_dists = torch.zeros_like(P[:,0])
        for l in range(n_leapfrog - 1):
            new_P = P + step_size * momentum if l == 0 else proposed_P + step_size * momentum
            _, energy_grad = energy_fn(new_P, grad = True)
            momentum = momentum + step_size * energy_grad
            path_dists = path_dists + (P - new_P).norm(dim = 1) if l == 0 else path_dists + (new_P - proposed_P).norm(dim = 1)
            proposed_P = new_P
        #
        if n_leapfrog == 1:
            proposed_P = P
        new_P = proposed_P + step_size * momentum
        path_dists += (new_P - proposed_P).norm(dim = 1)
        proposed_P = new_P
        energy, energy_grad = energy_fn(proposed_P, grad = True)
        momentum = momentum + step_size / 2 * energy_grad

        H_old = (prior_momentum**2).sum(dim = 1)/2 - prior_energy
        H_new = (momentum**2).sum(dim = 1)/2 - energy
        alpha = torch.minimum(torch.ones_like(H_new), (H_old-H_new).exp())
        U = torch.rand_like(alpha)
        condition = U < alpha
        # domain_condition = (torch.maximum(proposed_P.abs() - 1, torch.zeros_like(proposed_P)) == 0).prod(dim = 1)
        # full_condition = torch.logical_and(condition, domain_condition)
        full_condition = condition

        acceptance_ratio = torch.count_nonzero(full_condition) / full_condition.shape[0]
        if False: # s % 1 == 0:
            print("step",s,"/",burn_in,"acceptance",acceptance_ratio,"mean travel",path_dists.mean())
        P = torch.where(full_condition.unsqueeze(1), proposed_P, P)

        # store
        if s >= burn_in:
            chains.append(P)
    #
    return torch.stack(chains, dim = 1) if retain_chains else torch.cat(chains, dim = 0)
#

@torch.no_grad()
def variance(model_fn : Callable[[TensorType["sim", "point", "coord"], TensorType["sim", "param"]], TensorType["sim", "point", "out"]], P : TensorType["sim", "param"], X : TensorType["point", "coord"], batch_size : int = 2**12, normalize : bool = False):
    V = torch.zeros_like(X[:,0])
    for n in range(0, X.shape[0], batch_size):
        sdx, edx = n, min(n+batch_size, X.shape[0])
        X_sub = X[sdx:edx]
        X_aug = X_sub.unsqueeze(0) * torch.ones(P.shape[0], 1, 1, device = X.device)
        vecs = model_fn(X_aug, P)
        if normalize:
            vecs = vecs / (1e-12 + vecs.norm(dim = -1, keepdim = True))
        V[sdx:edx] = vecs.std(dim = 0).mean(dim = 1)
    #
    return V
#