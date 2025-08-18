from data.gerris import GerrisSim
from data.waterlily import WaterLilySim

from siren.net import ParamSiren, EnsembleParamSiren

import os
import json
import argparse

import numpy as np
import torch
import math
import sys

from typing import Callable, Tuple, Optional
from torchtyping import TensorType

def sse(Y_pred : torch.tensor, Y_gt : torch.tensor):
    return ((Y_pred.reshape(Y_pred.shape[0], -1) - Y_gt.reshape(Y_gt.shape[0], -1))**2).sum()
#

def evaluate(prediction_function, simulation_dataset, batch_size, error_func):
    P, X, Y = simulation_dataset

    P = P.to("cuda")
    X = X.unsqueeze(0).to("cuda")
    Y = Y.unsqueeze(0).to("cuda")

    max_Y = torch.max(Y)
    min_Y = torch.min(Y)
    sse = 0
    std = 0
    for b in range(0, X.shape[1], batch_size):
        sdx, edx = b, min(b+batch_size, X.shape[1])
        X_sampled = X[:,sdx:edx]
        Y_sampled = Y[:,sdx:edx]
        with torch.no_grad():
            Y_pred, Y_std = prediction_function(X_sampled, P)
        sse += error_func(Y_sampled, Y_pred)
        std += Y_std.squeeze(0).sum(dim = 0)
    #
    mse = sse / X.shape[1]
    std = std / X.shape[1]
    # print("std",std)
    psnr = 10.0*torch.log10((max_Y-min_Y)**2 / mse)
    return mse, psnr
#

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="path to dataset directory")
    parser.add_argument("--net", type=str, required=True, help="path to directory where network resides")
    parser.add_argument("--out", type=str, default="None", help="optionally read/write from one file")
    device = "cuda"

    opt = parser.parse_args()

    net_filename = os.path.join(opt.net, "net.pth")
    net_metadata_filename = os.path.join(opt.net, "net.json")
    net_metadata = json.load(open(net_metadata_filename, "r"))

    Y_scale = net_metadata["Y_scale"]

    n_sims = net_metadata["total_sims"]
    if net_metadata["simulation"] == "wl":
        sim_data = WaterLilySim(opt.data_dir, net_metadata["data_seed"], net_metadata["training_size"], n_sims = n_sims)
    elif net_metadata["simulation"] == "gerris":
        sim_data = GerrisSim(opt.data_dir, net_metadata["data_seed"], net_metadata["training_size"], n_sims = n_sims)
    #
    train_params = sim_data.normalize_params(sim_data.train_params).to("cuda")
    test_params = sim_data.normalize_params(sim_data.test_params).to("cuda")

    if opt.out == "None":
        evaluation = []
        out = os.path.join(opt.net, "evaluation.json")
    #
    else:
        out = opt.out
        evaluation = []
        if os.path.exists(opt.out):
            out_file = open(out, "r")
            evaluation = json.load(out_file)
            out_file.close()
        #
    #

    if net_metadata["net_type"] == "ParamSIREN":
        model = ParamSiren(net_metadata["d_in"], sim_data.param_D, net_metadata["d_out"], net_metadata["D"], net_metadata["n_hidden"], w0 = net_metadata["w0"], p_w0 = net_metadata["p_w0"]).to("cuda")
        model.load_state_dict(torch.load(net_filename))

        test_err = []
        ave_psnr = 0
        for idx in range(len(sim_data.test_params)):
            test_id = sim_data.test_sims[idx]
            P, X, Y = sim_data.get_test_field(idx, Y_transform = lambda y : Y_scale*y, normalize_P = True)

            P = P.to("cuda")
            X = X.unsqueeze(0).to("cuda")
            Y = Y.unsqueeze(0).to("cuda")

            max_Y = torch.max(Y)
            min_Y = torch.min(Y)
            sse = 0
            mean_std = 0
            batch_size = 2**14
            for b in range(0, X.shape[1], batch_size):
                sdx, edx = b, min(b+batch_size, X.shape[1])
                X_sampled = X[:,sdx:edx]
                Y_sampled = Y[:,sdx:edx]
                with torch.no_grad():
                    Y_pred = model(X_sampled, P)[0]
                sse += ((Y_pred.squeeze() - Y_sampled.squeeze())**2).sum()
            #
            mse = sse / X.shape[1]
            psnr = 10.0*torch.log10((max_Y-min_Y)**2 / mse)
            ave_psnr += psnr
            if (idx+1)%10 == 0:
                print("Ave PSNR",idx,ave_psnr / (idx+1),'MSE',mse)

            test_err.append({"id" : int(test_id), "MSE" : mse.cpu().item(), "PSNR" : psnr.cpu().item()})
        #
        print("average PSNR",(ave_psnr / len(sim_data.test_params)))
        evaluation.extend(test_err)
        json.dump(evaluation, open(out, 'w'))
    #
    elif net_metadata["net_type"] == "EnsembleParamSIREN":
        model = EnsembleParamSiren(net_metadata["d_in"], sim_data.param_D, net_metadata["d_out"], net_metadata["D"], net_metadata["n_hidden"], net_metadata["n_members"], w0 = net_metadata["w0"], p_w0 = net_metadata["p_w0"]).to("cuda")
        model.load_state_dict(torch.load(net_filename))

        test_err = []
        for idx in range(len(sim_data.test_params)):
            test_id = sim_data.test_sims[idx]
            P, X, Y = sim_data.get_test_field(idx, Y_transform = lambda y : Y_scale*y, normalize_P = True)

            P = P.to("cuda")
            X = X.unsqueeze(0).to("cuda")
            Y = Y.unsqueeze(0).to("cuda")

            max_Y = torch.max(Y)
            min_Y = torch.min(Y)
            sse = 0
            mean_std = 0
            batch_size = 2**14
            for b in range(0, X.shape[1], batch_size):
                sdx, edx = b, min(b+batch_size, X.shape[1])
                X_sampled = X[:,sdx:edx]
                Y_sampled = Y[:,sdx:edx]
                with torch.no_grad():
                    Y_pred = model(X_sampled, P)
                F_mean = Y_pred.mean(dim = 2).squeeze()
                F_std = Y_pred.std(dim = 2)
                sse += ((F_mean - Y_sampled.squeeze())**2).sum()
                mean_std += F_std.sum()
            #
            mse = sse / X.shape[1]
            mean_std = mean_std / X.shape[1]
            psnr = 10.0*torch.log10((max_Y-min_Y)**2 / mse)
            print("PSNR",psnr,"std",mean_std)

            test_err.append({"id" : int(test_id), "MSE" : mse.cpu().item(), "PSNR" : psnr.cpu().item(), "std" : mean_std.cpu().item()})
        #
        evaluation.extend(test_err)
        json.dump(evaluation, open(out, 'w'))
    #
#