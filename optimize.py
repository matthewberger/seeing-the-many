from data.gerris import GerrisSim
from data.waterlily import WaterLilySim

from siren.net import ParamSiren, EnsembleParamSiren

import os
import json
import argparse
import time

import numpy as np
import torch

def reflection(X):
    X_neg = X < -1
    X_pos = X > 1
    X_signs = torch.ones_like(X)
    X_signs[torch.logical_or(X_neg, X_pos)] = -1
    X_shift = torch.zeros_like(X)
    X_shift[X_neg] = -2
    X_shift[X_pos] = 2
    return X_shift + X_signs * X
#

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="directory to data")
    parser.add_argument("--out", type=str, required=True, help="output directory for net and metadata")

    parser.add_argument("--simulation_data", type=str, default = "gerris", help="simulation [gerris, wl]")
    parser.add_argument("--data_seed", type=int, default=42, help="seed to uniquely identify a dataset")

    parser.add_argument("--d_in", type=int, default=3, help="input dimensionality, default is 3 for space + time")
    parser.add_argument("--d_out", type=int, default=2, help="output dimensionality, default is 2 for 2D vector field")

    parser.add_argument("--Y_scale", type=float, default=0.3, help="output scale")

    parser.add_argument("--D", type=int, default=256, help="layer width")
    parser.add_argument("--n_hidden", type=int, default=4, help="number of hidden layers")
    parser.add_argument("--n_members", type=int, default=10, help="number of ensemble members (for deep ensembles)")

    parser.add_argument("--w0", type=float, default=30, help="frequency scaling")
    parser.add_argument("--p_w0", type=float, default=10, help="parameter frequency scaling")

    parser.add_argument("--net_type", type=str, default="ParamSIREN", help="type of network")

    parser.add_argument("--batch_size", type=int, default=60000, help="batch size")
    parser.add_argument("--data_storage", type=int, default=2e8, help="how much data to store at once in memory")
    parser.add_argument("--n_params", type=int, default=100, help="number of parameter configurations for training")
    parser.add_argument("--total_params", type=int, default=1000, help="total number of parameter configurations")

    parser.add_argument("--lr", type=float, default=2e-4, help="learning rate for SIREN")
    parser.add_argument("--n_steps", type=int, default=50000, help="number of optimization steps")
    parser.add_argument("--update_mult", type=int, default=1, help="number of passes to make over data subset in memory")
    parser.add_argument("--update_freq", type=int, default=500, help="frequency with which to display optimization statistics")

    opt = parser.parse_args()

    os.makedirs(opt.out, exist_ok=True)

    if opt.simulation_data == "wl":
        sim_data = WaterLilySim(opt.data_dir, opt.data_seed, opt.n_params, n_sims = opt.total_params)
    elif opt.simulation_data == "gerris":
        sim_data = GerrisSim(opt.data_dir, opt.data_seed, opt.n_params, is_train = True, n_sims = opt.total_params)
    #

    def data_creator(clear = False):
        return sim_data.data_sampler(t_subsample = 40 if opt.simulation_data == "gerris" else 400, Y_transform = lambda y : opt.Y_scale*y, max_samples = opt.data_storage, clear = clear)
    #

    if opt.net_type == "ParamSIREN":
        model = ParamSiren(opt.d_in, sim_data.param_D, opt.d_out, opt.D, opt.n_hidden, w0 = opt.w0, p_w0 = opt.p_w0).to("cuda")
        optimization_parameters = {}
    #
    elif opt.net_type == "EnsembleParamSIREN":
        model = EnsembleParamSiren(opt.d_in, sim_data.param_D, opt.d_out, opt.D, opt.n_hidden, opt.n_members, w0 = opt.w0, p_w0 = opt.p_w0).to("cuda")
        optimization_parameters = {}
        opt.batch_size = opt.batch_size*opt.n_members
        opt.update_mult = opt.update_mult*opt.n_members
    #
    else:
        print("unknown option",opt.net_type)
        import sys
        sys.exit(1)
    #

    optimization = model.setup_optimization(opt.lr, opt.n_steps, optimization_parameters)

    optimizers = optimization["optimizers"]
    predictor = optimization["prediction"]
    nll = optimization["nll"]
    regularizers = optimization["regs"]
    lr_update = optimization["lr_update"]
    diagnostics = optimization["diagnostics"]

    update_iter = opt.update_mult*int(opt.data_storage / opt.batch_size)

    ave_mse, max_val, min_val = 0, -1e10, 1e10
    ave_regs = {}
    for reg_name in regularizers:
        ave_regs[reg_name] = 0

    global_tick = time.time()
    tick = time.time()
    for i in range(opt.n_steps):
        if i % update_iter == 0:
            if i != 0:
                data_sampler = data_creator(True)
            data_sampler = data_creator(False)
        #

        P, X, Y = data_sampler(opt.batch_size, min(opt.n_params, 128), normalize_params = True, retrieve_param_inds = False)
        P = P.to("cuda")
        X = X.to("cuda")
        Y = Y.to("cuda")

        if i > 0 and (i+1)%opt.update_freq == 0:
            tock = time.time()
            print("step",i,"MSE",ave_mse/opt.update_freq,"PSNR",10.0*np.log10((max_val-min_val)**2 / (ave_mse/opt.update_freq)),"~",(tock-tick),"s")
            for reg_name in regularizers:
                print("   ",reg_name,"->",ave_regs[reg_name] / opt.update_freq)
                ave_regs[reg_name] = 0
            for diagnostic_name in diagnostics:
                print("   ",diagnostic_name,"->",diagnostics[diagnostic_name](X, P))
            ave_mse = 0
            tick = time.time()
        #

        for optimizer_name in optimizers:
            optimizers[optimizer_name].zero_grad()

        max_val = max(Y.max().cpu().item(), max_val)
        min_val = min(Y.min().cpu().item(), min_val)

        pred = predictor(X, P)

        likelihood = nll(pred, Y)
        nll_term = likelihood["nll"]
        ave_mse += likelihood["mse"].detach().cpu().item()

        all_terms = nll_term
        for reg_name in regularizers:
            reg_term = regularizers[reg_name](X, P, pred)
            all_terms += optimization_parameters[reg_name] * reg_term
            ave_regs[reg_name] += reg_term.detach().cpu().item()

        all_terms.backward()
        for optimizer_name in optimizers:
            optimizers[optimizer_name].step()

        lr_update(i)
    #
    global_tock = time.time()

    '''
    Write out network, and metadata, to disk
    '''
    net_metadata = {}
    net_metadata["net"] = "net.pth"
    net_metadata["simulation"] = opt.simulation_data

    net_metadata["net_type"] = opt.net_type
    if opt.net_type == "EnsembleParamSIREN":
        net_metadata["n_members"] = opt.n_members
    #

    net_metadata["d_in"] = opt.d_in
    net_metadata["d_out"] = opt.d_out
    net_metadata["D"] = opt.D
    net_metadata["param_D"] = sim_data.param_D
    net_metadata["n_hidden"] = opt.n_hidden

    net_metadata["w0"] = model.w0
    net_metadata["p_w0"] = model.p_w0

    net_metadata["Y_scale"] = opt.Y_scale

    net_metadata["n_steps"] = opt.n_steps
    net_metadata["lr"] = opt.lr
    net_metadata["data_seed"] = opt.data_seed
    net_metadata["data_dir"] = opt.data_dir
    net_metadata["training_size"] = opt.n_params
    net_metadata["total_sims"] = opt.total_params

    net_metadata["training_time"] = global_tock - global_tick

    json.dump(net_metadata, open(os.path.join(opt.out, "net.json"), "w"))
    torch.save(model.state_dict(), os.path.join(opt.out, net_metadata["net"]))
#