import torch
import torch.nn.functional as F
from torchtyping import TensorType

import numpy as np
import math

def init(D_in : int, D_out : int, w0 : float = 1.0, pe_layer : bool = False, act : str = "sin", bias : bool = True) -> TensorType["out", "in + 1"]:
    if pe_layer:
        scale = 1/D_in
    else:
        scale = np.sqrt(6/D_in) / w0 if act == "sin" else np.sqrt(1/D_in)
    #
    weight_and_bias = torch.zeros(D_out, D_in+1) if bias else torch.zeros(D_out, D_in)
    weight_and_bias[:,:D_in] = scale * (2 * torch.rand(D_out,D_in) - 1)
    return weight_and_bias
#

def bacon_weight_init(D_in : int, D_out : int, bias : bool = True) -> TensorType["out", "in + 1"]:
    scale = np.sqrt(6/D_in)
    weight_and_bias = scale * (2 * torch.rand(D_out,D_in+1) - 1) if bias else scale * (2 * torch.rand(D_out,D_in) - 1)
    return weight_and_bias
#

def bacon_coordinate_init(D_in : int, D_out : int, B : TensorType["D_in"], zero_bias : bool = False) -> TensorType["out", "in + 1"]:
    weight_and_bias = torch.zeros(D_out, D_in+1)
    weight_and_bias[:,:D_in] = B.unsqueeze(0) * (2 * torch.rand(D_out,D_in) - 1)
    if not zero_bias:
        weight_and_bias[:,D_in] = math.pi * (2 * torch.rand(D_out) - 1)
    return weight_and_bias
#

def linear_map(Z_in : TensorType["batch", "in"], params : TensorType["out", "in"]) -> TensorType["batch", "out"]:
    return F.linear(Z_in, params)
#

def affine_map(Z_in : TensorType["batch", "in"], params : TensorType["out", "in + 1"]) -> TensorType["batch", "out"]:
    in_D = params.shape[1]
    return F.linear(Z_in, params[:, :in_D-1], params[:, in_D-1])
#

def wab_affine_map(Z_in : TensorType["batch", "in"], W : TensorType["out", "in"], b : TensorType["out"]) -> TensorType["batch", "out"]:
    return F.linear(Z_in, W, b)
#

def compute_base_R(n_dim, n_samples, n_levels, layer_width, split_factor = 1.65):
    s_sum = 0
    for level in range(n_levels):
        s_sum += math.pow(split_factor, (n_dim-0) * level)
    return round(math.pow(n_samples * (n_levels / layer_width) / s_sum, 1 / (n_dim-0)))
#

def compute_all_R(n_dim, n_samples, n_levels, layer_width, split_factor = 1.65):
    base_r = compute_base_R(n_dim, n_samples, n_levels, layer_width, split_factor)
    f_size = []
    for ldx in range(n_levels):
        r = int(base_r * math.pow(split_factor, ldx))
        f_size.append(r)
    return f_size
#

def compute_multilevel_res(base_r, n_levels, split_factor = 1.65):
    f_size = []
    for ldx in range(n_levels):
        r = int(base_r * math.pow(split_factor, ldx))
        f_size.append(r)
    return f_size
#