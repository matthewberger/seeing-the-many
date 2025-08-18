import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from net_utils import init, affine_map, linear_map

from torchtyping import TensorType
from typing import Dict, List, Any

class ParamSiren(nn.Module):
    def __init__(self, d_in : int, d_param : int, d_out : int, D : int, n_hidden : int, w0 : float = 30, p_w0 : float = 5) -> None:
        super().__init__()

        self.d_in = d_in
        self.d_param = d_param
        self.d_out = d_out
        self.D = D
        self.n_hidden = n_hidden
        self.w0 = w0
        self.p_w0 = p_w0

        self.act = lambda x : torch.sin(self.w0 * x)

        self.coord_pe = nn.Parameter(0.5*init(self.d_in, self.D, self.w0, pe_layer = True))
        self.param_pe = nn.Parameter(0.5*init(self.d_param, self.D, self.w0, pe_layer = True, bias = False))
        self.hidden_layers = nn.ParameterList([nn.Parameter(init(self.D, self.D, self.w0)) for _ in range(self.n_hidden)])
        self.last_layer = nn.Parameter(init(self.D, self.d_out, self.w0))
    #

    def setup_optimization(self, lr : float, n_steps : int, optimization_hyperparameters : Dict[str, Any]) -> Dict[str, Any]:
        optimization = {}

        # single optimizer for all model parameters
        siren_optimizer = optim.Adam(self.parameters(), lr = lr)
        optimization["optimizers"] = {"SIREN" : siren_optimizer}

        # prediction: standard forward pass
        optimization["prediction"] = lambda X, P : self.forward(X, P)

        # NLL: mse
        def mse(Y_pred, Y_gt):
            loss = ((Y_pred - Y_gt)**2).mean()
            return {"nll" : loss, "mse" : loss.detach(), "std" : loss.detach()}
        #
        optimization["nll"] = mse

        # no regularization, no diagnostics
        optimization["regs"] = {}
        optimization["diagnostics"] = {}

        # linear annealing of learning rate
        def linear_annealing(step : int):
            for param_group in siren_optimizer.param_groups:
                param_group["lr"] = lr*(1 - step/n_steps)
            #
        #
        optimization["lr_update"] = linear_annealing

        return optimization
    #

    def forward_to_feat(self, X : TensorType["sims", "points", "coord"], P : TensorType["sims", "param"]) -> TensorType["sims", "points", "vec"]:
        coord_pe_shape = list(X.shape)[:-1] + [self.D]
        P_pe_shape = list(P.shape)[:-1] + [self.D]

        H_coord = affine_map(X.view(-1, self.d_in), self.coord_pe).view(coord_pe_shape)
        H_param = linear_map(P.view(-1, self.d_param), self.param_pe).view(P_pe_shape)
        Z = torch.sin(self.w0*H_coord + self.p_w0*H_param.unsqueeze(1))
        Z = Z.view(-1, self.D)
        for layer in self.hidden_layers:
            Z = self.act(affine_map(Z, layer))
        #
        return Z
    #

    def forward(self, X : TensorType["sims", "points", "coord"], P : TensorType["sims", "param"]) -> TensorType["sims", "points", "vec"]:
        coord_pe_shape = list(X.shape)[:-1] + [self.D]
        P_pe_shape = list(P.shape)[:-1] + [self.D]

        H_coord = affine_map(X.view(-1, self.d_in), self.coord_pe).view(coord_pe_shape)
        H_param = linear_map(P.view(-1, self.d_param), self.param_pe).view(P_pe_shape)
        Z = torch.sin(self.w0*H_coord + self.p_w0*H_param.unsqueeze(1))
        Y_shape = list(Z.shape)[:-1] + [self.d_out]
        Z = Z.view(-1, self.D)
        for layer in self.hidden_layers:
            Z = self.act(affine_map(Z, layer))
        #
        return affine_map(Z, self.last_layer).view(Y_shape)
    #

    def batch_forward(self, X : TensorType["batch", "coord"], P : TensorType["batch", "param"]) -> TensorType["batch", "vec"]:
        H_coord = affine_map(X, self.coord_pe)
        H_param = linear_map(P, self.param_pe)
        Z = torch.sin(self.w0*H_coord + self.p_w0*H_param)
        for layer in self.hidden_layers:
            Z = self.act(affine_map(Z, layer))
        #
        return affine_map(Z, self.last_layer)
    #
#

class EnsembleParamSiren(nn.Module):
    def __init__(self, d_in : int, d_param : int, d_out : int, D : int, n_hidden : int, n_members : int, w0 : float = 30, p_w0 : float = 5) -> None:
        super().__init__()

        self.d_in = d_in
        self.d_param = d_param
        self.d_out = d_out
        self.D = D
        self.n_hidden = n_hidden
        self.n_members = n_members
        self.w0 = w0
        self.p_w0 = p_w0

        self.act = lambda x : torch.sin(self.w0 * x)

        self.coord_pe = nn.Parameter(0.5*init(self.d_in, self.D, self.w0, pe_layer = True))
        self.param_pe = nn.Parameter(0.5*init(self.d_param, self.D, self.w0, pe_layer = True, bias = False))
        def form_ensemble_mat(D_in, D_out):
            return torch.stack([init(D_in, D_out, self.w0) for _ in range(self.n_members)], dim = 0)
        self.hidden_layers = nn.ParameterList([nn.Parameter(form_ensemble_mat(self.D, self.D)) for _ in range(self.n_hidden)])
        self.last_layer = nn.Parameter(form_ensemble_mat(self.D, self.d_out))

        self.bmm_recipe = "...i,oi->...o"
        self.ensemble_recipe = "...bi,boi->...bo"
    #

    def setup_optimization(self, lr : float, n_steps : int, optimization_hyperparameters : Dict[str, Any]) -> Dict[str, Any]:
        optimization = {}

        # single optimizer for all model parameters
        siren_optimizer = optim.Adam(self.parameters(), lr = lr)
        optimization["optimizers"] = {"SIREN" : siren_optimizer}

        # prediction: standard forward pass
        optimization["prediction"] = lambda X, P : self.distinct_forward(X, P)

        # NLL: mse
        def mse(Y_pred, Y_gt):
            loss = ((Y_pred - Y_gt)**2).mean()
            return {"nll" : loss, "mse" : loss.detach(), "std" : loss.detach()}
        #
        optimization["nll"] = mse

        # no regularization, no diagnostics
        optimization["regs"] = {}
        optimization["diagnostics"] = {}

        # linear annealing of learning rate
        def linear_annealing(step : int):
            for param_group in siren_optimizer.param_groups:
                param_group["lr"] = lr*(1 - step/n_steps)
            #
        #
        optimization["lr_update"] = linear_annealing

        return optimization
    #

    def distinct_forward(self, X : TensorType["sims", "points", "coord"], P : TensorType["sims", "param"]) -> TensorType["sims", "points", "vec"]:
        X_ensemble = X.view(X.shape[0], X.shape[1]//self.n_members, self.n_members, X.shape[-1])
        H_coord = self.w0*(torch.einsum(self.bmm_recipe, X_ensemble, self.coord_pe[:,:-1]) + self.coord_pe[:,-1])
        H_param = self.p_w0*torch.einsum(self.bmm_recipe, P, self.param_pe)
        Z_ensemble = torch.sin(H_coord + H_param.unsqueeze(1).unsqueeze(1))
        for layer in self.hidden_layers:
            Z_ensemble = self.act(torch.einsum(self.ensemble_recipe, Z_ensemble, layer[...,:-1]) + layer[...,-1].unsqueeze(0).unsqueeze(0))
        #
        out = torch.einsum(self.ensemble_recipe, Z_ensemble, self.last_layer[...,:-1]) + self.last_layer[...,-1].unsqueeze(0).unsqueeze(0)
        return out.reshape(list(X.shape)[:-1] + [self.d_out])
    #

    def forward(self, X : TensorType["sims", "points", "coord"], P : TensorType["sims", "param"]) -> TensorType["sims", "points", "vec"]:
        H_coord = self.w0*(torch.einsum(self.bmm_recipe, X, self.coord_pe[:,:-1]) + self.coord_pe[:,-1])
        H_param = self.p_w0*torch.einsum(self.bmm_recipe, P, self.param_pe)
        Z_ensemble = torch.sin(H_coord + H_param.unsqueeze(1)).unsqueeze(-2) * torch.ones(1, 1, self.n_members, 1, device = X.device)
        for layer in self.hidden_layers:
            Z_ensemble = self.act(torch.einsum(self.ensemble_recipe, Z_ensemble, layer[...,:-1]) + layer[...,-1].unsqueeze(0).unsqueeze(0))
        #
        return torch.einsum(self.ensemble_recipe, Z_ensemble, self.last_layer[...,:-1]) + self.last_layer[...,-1].unsqueeze(0).unsqueeze(0)
    #
#