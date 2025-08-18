import torch
import math
from torch.autograd.functional import jacobian

from torchtyping import TensorType
from typing import Dict, Any, Callable, Tuple

import os

class NonparametricFIMDensity:
    def __init__(self, train_params : TensorType["sims", "param"], X : TensorType["points", "coord"], Y_scale : float, model_fn : Callable[[TensorType["batch", "coord"], TensorType["batch", "param"]], TensorType["batch", "output"]]) -> None:
        self.train_params = train_params
        self.X = X
        self.Y_scale = Y_scale
        self.model_fn = model_fn

        self.N, self.d_in = self.X.shape
        self.M, self.d_param = self.train_params.shape
    #

    def length_scales(self, param_k : int = 1, fim_k : int = 1) -> float:
        train_params_sqd = (self.train_params**2).sum(dim = 1, keepdims = True)
        euclidean_dists = (train_params_sqd + train_params_sqd.T - 2 * self.train_params @ self.train_params.T).sqrt()
        sorted_dists = torch.sort(euclidean_dists, dim = 1)[0]
        nearest_dists = sorted_dists[:,param_k]
        param_length_scale = nearest_dists.mean().cpu().item()

        train_params_T = torch.einsum("Bi, Noi -> BNo", self.train_params, self.fim)
        P_fim_sqd = (train_params_T * self.train_params.unsqueeze(1)).sum(dim = 2)
        train_fim_sqd = (torch.einsum("Ni, Noi -> No", self.train_params, self.fim) * self.train_params).sum(dim = 1, keepdims = True)
        P_fim_train = (train_params_T * self.train_params.unsqueeze(0)).sum(dim = 2)
        euclidean_dists = (P_fim_sqd + train_fim_sqd.T - 2 * P_fim_train).sqrt()
        sorted_dists = torch.sort(euclidean_dists, dim = 1)[0]
        nearest_dists = sorted_dists[:,fim_k]
        fim_length_scale = nearest_dists.mean().cpu().item()

        return param_length_scale, fim_length_scale
    #

    def compute_fim(self, batch_size : int = 2**18, out_filename = None, compute_it = False, normalized = False) -> None:
        def reduced_model_fn(X_batch, P_batch):
            return self.model_fn(X_batch, P_batch).sum(dim = 0)
        #

        if out_filename is None or not os.path.exists(out_filename) or compute_it:
            self.fim = torch.zeros(self.M, self.d_param, self.d_param, device = self.X.device)
            for pdx, P in enumerate(self.train_params):
                ave_Y = 0
                for sdx in range(0, self.N, batch_size):
                    edx = min(self.N, sdx+batch_size)
                    X_batch = self.X[sdx:edx]
                    P_batch = P.unsqueeze(0) * torch.ones(X_batch.shape[0], 1, device = self.X.device)
                    if normalized:
                        with torch.no_grad():
                            Y = self.model_fn(X_batch, P_batch)
                            ave_Y += (Y**2).sum(dim = 1).sum()
                        #
                    #
                    full_jac = jacobian(reduced_model_fn, (X_batch, P_batch))
                    jac_P = torch.swapaxes(full_jac[1], 0, 1)
                    for d in range(jac_P.shape[1]):
                        self.fim[pdx] += jac_P[:,d].T @ jac_P[:,d]
                #
                ave_Y /= self.N
                print("training parameter",pdx)
                if normalized:
                    self.fim[pdx] = self.fim[pdx] / ave_Y
            #
            self.fim /= (self.N / 2)
            if out_filename is not None:
                torch.save(self.fim, out_filename)
            #
        #
        elif os.path.exists(out_filename):
            self.fim = torch.load(out_filename)
        #
        else:
            print("File",out_filename,"does not exist")
            raise
        #
    #

    def log_density_estimate(self, P : TensorType["batch", "param"], param_bandwidth : float, fim_bandwidth : float) -> TensorType["batch"]:
        inv_cov = self.fim / fim_bandwidth**2 + torch.eye(self.d_param, device = "cuda").unsqueeze(0) * torch.ones(self.M, 1, 1, device = "cuda") / param_bandwidth**2
        cov = torch.linalg.inv(inv_cov)
        L = torch.linalg.cholesky(cov)

        P_T = torch.einsum("Bi, Noi -> BNo", P, inv_cov)
        P_fim_sqd = (P_T * P.unsqueeze(1)).sum(dim = 2)
        train_fim_sqd = (torch.einsum("Ni, Noi -> No", self.train_params, inv_cov) * self.train_params).sum(dim = 1, keepdims = True)
        P_fim_train = (P_T * self.train_params.unsqueeze(0)).sum(dim = 2)
        exp_arg = (P_fim_sqd + train_fim_sqd.T - 2 * P_fim_train) / 2
        log_weights = math.log(self.M)
        log_normalization = math.log(math.pi) * self.d_param / 2 + L[:,torch.arange(self.d_param),torch.arange(self.d_param)].log().sum(dim = 1).unsqueeze(0)

        # return torch.logsumexp(-(log_weights + log_normalization + exp_arg), dim = 1)
        return torch.logsumexp(-(exp_arg), dim = 1)
    #

    def sample(self, N : int, param_bandwidth : float, fim_bandwidth : float):
        inv_cov = self.fim / fim_bandwidth**2 + torch.eye(self.d_param, device = "cuda").unsqueeze(0) * torch.ones(self.M, 1, 1, device = "cuda") / param_bandwidth**2
        cov = torch.linalg.inv(inv_cov)
        L = torch.linalg.cholesky(cov)

        uniform_choice = torch.randint(0, self.M, (N,))
        L_choice = L[uniform_choice]
        mu_choice = self.train_params[uniform_choice]
        eps_choice = torch.randn(N, self.d_param, device = "cuda")

        return mu_choice + torch.einsum("Noi, Ni -> No", L_choice, eps_choice)
    #
#