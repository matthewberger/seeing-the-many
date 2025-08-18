import argparse
import os, json, sys
import time
import random

import torch
from siren.net import ParamSiren
from siren.fim import NonparametricFIMDensity
from energy import *
from mcmc import *
from hmc import *

from data.gerris import GerrisSim
from data.waterlily import WaterLilySim

import flask
from flask import Flask, request
from flask_cors import CORS

from torchtyping import TensorType
import math

app = Flask(__name__)
app.debug = True
CORS(app)

config_circle = {
    "name" : "circle",
    "radius" : 32,

    "n_chains" : 1000,
    "n_iters" : 1000,
    "field_width" : 400,
    "splom_size" : 400,
    "margin" : {
        "left" : 50,
        "middle" : 80,
        "right" : 40,
        "top" : 40,
        "bottom" : 60,
        "field" : 40,
    },

    "time_step" : 600.0,
    "param" : {
        "cx" : 110.5,
        "cy" : 140.5
    },

    "neighborhood" : {
        "radius" : 25,
        "spec_weight" : 8,
    },
}

config_assym_airfoil = {
    "name" : "assym_airfoil",

    "n_chains" : 200,
    "n_iters" : 1000,
    "field_width" : 500,
    "splom_size" : 400,
    "margin" : {
        "left" : 50,
        "middle" : 80,
        "right" : 40,
        "top" : 40,
        "bottom" : 60,
        "field" : 40,
    },

    "time_step" : 5.5,
    "param" : {
        "thickness" : 0.17,
        "camber" : 0.04,
        "camber_loc" : 0.55
    },

    "neighborhood" : {
        "radius" : 0.18,
        "spec_weight" : 60.0,
    },
}

config_rt = {
    "name" : "rt",

    "n_chains" : 1000,
    "n_iters" : 1000,
    "field_width" : 200,
    "splom_size" : 400,
    "margin" : {
        "left" : 50,
        "middle" : 80,
        "right" : 40,
        "top" : 40,
        "bottom" : 60,
        "field" : 40,
    },

    "time_step" : 0.8,
    "param" : {
        "amplitude" : 0.04,
        "frequency" : 1.2,
        "phase" : 0.0,
        "density" : 1.0
    },

    "neighborhood" : {
        "radius" : 0.18,
        "spec_weight" : 20,
    },
}

configs = {
    "circle" : config_circle,
    "assym_airfoil" : config_assym_airfoil,
    "rt" : config_rt,
}

hmc_config = {
    "n_chains" : 1000,
    "burn_in" : 50,
    "step_size" : math.sqrt(1e-4),
    "n_leapfrog" : 10,
    "steps_per_batch" : 5,
    "n_batch" : 20,
}

chains = None

def load_things(net_dir, data_dir):
    net_filename = os.path.join(net_dir, "net.pth")
    net_metadata_filename = os.path.join(net_dir, "net.json")
    net_metadata = json.load(open(net_metadata_filename, "r"))
    fim_filename = os.path.join(net_dir, "fim.th")

    Y_scale = net_metadata["Y_scale"]

    n_sims = net_metadata["total_sims"]
    if net_metadata["simulation"] == "wl":
        sim_data = WaterLilySim(data_dir, net_metadata["data_seed"], net_metadata["training_size"], n_sims = n_sims)
        domain_ext = sim_data.domain_exts.to("cuda")
        full_domain_ext = domain_ext.clone()
    elif net_metadata["simulation"] == "gerris":
        sim_data = GerrisSim(data_dir, net_metadata["data_seed"], net_metadata["training_size"], n_sims = n_sims)
        domain_ext = sim_data.domain_exts.to("cuda")
        full_domain_ext = domain_ext.clone()
        if "rt" in data_dir:
            domain_ext[0,1] = -1.0
            domain_ext[1,1] = 1.0
    #

    param_ext = sim_data.param_exts.to("cuda")
    params = sim_data.param_info

    train_params = sim_data.normalize_params(sim_data.train_params).to("cuda")
    test_params = sim_data.normalize_params(sim_data.test_params).to("cuda")

    model = ParamSiren(net_metadata["d_in"], sim_data.param_D, net_metadata["d_out"], net_metadata["D"], net_metadata["n_hidden"], w0 = net_metadata["w0"], p_w0 = net_metadata["p_w0"]).to("cuda")
    model.load_state_dict(torch.load(net_filename))

    space = 2*torch.rand(2**20, 2, device = "cuda")-1
    time = 2*torch.rand(2**20, 1, device = "cuda")-1
    X = torch.concat((space, time), dim = 1)
    fim_density = NonparametricFIMDensity(train_params, X, Y_scale, model.batch_forward)
    fim_density.compute_fim(out_filename = fim_filename, compute_it = False)

    things = {"model" : model, "dataset" : sim_data, "train_params" : train_params, "test_params" : test_params, "fim_density" : fim_density}
    things["domain_ext"] = domain_ext
    things["full_domain_ext"] = full_domain_ext
    things["param_ext"] = param_ext
    things["params"] = params
    things["Y_scale"] = Y_scale

    return things
#

def transform_to_domain(X : TensorType["batch", "point"]):
    return full_domain_ext[:1] + (full_domain_ext[1:] - full_domain_ext[:1]) * 0.5 * (X+1)
#

def model_fn(normalize_P = True, normalize_out = False, subtract_background = False):
    def evaluator(X : TensorType["sim", "point", "coord"], P : TensorType["sim", "parm"]) -> TensorType["sim", "point", "feat"]:
        X_normalized = 2 * (X - full_domain_ext[:1].unsqueeze(0)) / (full_domain_ext[1:] - full_domain_ext[:1]).unsqueeze(0) - 1
        P_normalized = 2 * (P - param_ext[:1]) / (param_ext[1:] - param_ext[:1]) - 1 if normalize_P else P

        if subtract_background:
            model_out = model(X_normalized, P_normalized) / Y_scale - torch.tensor([1.0, 0.0], device = X.device).view(1, 1, 2)
        else:
            model_out = model(X_normalized, P_normalized) / Y_scale

        if normalize_out:
            return model_out / (1e-12 + model_out.norm(dim = -1, keepdim = True))
        return model_out
    #
    return evaluator
#

@app.route('/get_simulation', methods=['POST'])
def get_simulation():
    res = flask.request.json["res"]
    subtract_background = flask.request.json["subtract_background"]
    if "t" in flask.request.json:
        t = flask.request.json["t"]
        selected_param = torch.tensor(flask.request.json["selected_param"], dtype = torch.float).to("cuda")
    else:
        all_params = torch.tensor(flask.request.json["selected_param"], dtype = torch.float).to("cuda")
        selected_param = all_params[:-1]
        t = all_params[-1]

    domain_lengths = domain_ext[1] - domain_ext[0]
    if domain_lengths[0] > domain_lengths[1]:
        res_x = res
        res_y = int(res * domain_lengths[1] / domain_lengths[0])
    else:
        res_x = int(res * domain_lengths[0] / domain_lengths[1])
        res_y = res
    x_samples = torch.linspace(domain_ext[0,0], domain_ext[1,0], res_x+1, device = "cuda")[:-1]
    y_samples = torch.linspace(domain_ext[0,1], domain_ext[1,1], res_y+1, device = "cuda")[:-1]
    x_spacing, y_spacing = x_samples[1] - x_samples[0], y_samples[1] - y_samples[0]
    staggered_grid = torch.stack(torch.meshgrid((x_samples, y_samples), indexing = "ij"), dim = -1).view(-1, 2)
    torch.manual_seed(1)
    staggered_grid[:,0] += x_spacing * 0.5 * torch.rand_like(staggered_grid[:,0])
    staggered_grid[:,1] += y_spacing * 0.5 * torch.rand_like(staggered_grid[:,1])

    X = torch.cat((staggered_grid, t*torch.ones_like(staggered_grid[:,0:1])), dim = 1)

    model_evaluator = model_fn(normalize_P = True, subtract_background = subtract_background)
    with torch.no_grad():
        field = model_evaluator(X.unsqueeze(0), selected_param.unsqueeze(0)).squeeze(0)
        return flask.jsonify({"positions" : staggered_grid.cpu().tolist(), "vectors" : field.cpu().tolist()})
    #
#

def collect_in_distribution(normalized_samples):
    query = torch.ones_like(normalized_samples[:,0], dtype = torch.bool)
    for d in range(normalized_samples.shape[1]):
        query = torch.logical_and(query, torch.logical_and(normalized_samples[:,d] > -1, normalized_samples[:,d] < 1))
    #
    return normalized_samples[query]
#

@torch.no_grad()
def spec_threshold(spec, normalized_samples, C, batch_size = 2**14):
    N = normalized_samples.shape[0]
    spec_eval = torch.zeros_like(normalized_samples[:,0])
    for n in range(0, N, batch_size):
        sdx, edx = n, min(n+batch_size, N)
        spec_eval[sdx:edx] = spec(normalized_samples[sdx:edx])
    #
    condition = torch.exp(C * spec_eval) > 0.004
    return normalized_samples[condition]
#

def compute_variance(P, t, is_normalized = True, subtract_background = False):
    x_samples = torch.linspace(domain_ext[0,0], domain_ext[1,0], sim_config["field_width"]+1, device = "cuda")[:-1]
    field_height = int(sim_config["field_width"] * (domain_ext[1,1] - domain_ext[0,1]).cpu().item() / (domain_ext[1,0] - domain_ext[0,0]).cpu().item())
    y_samples = torch.linspace(domain_ext[0,1], domain_ext[1,1], field_height+1, device = "cuda")[:-1]
    x_spacing, y_spacing = x_samples[1] - x_samples[0], y_samples[1] - y_samples[0]
    staggered_grid = torch.stack(torch.meshgrid((x_samples, y_samples), indexing = "ij"), dim = -1).view(-1, 2)
    staggered_grid[:,0] += x_spacing * 0.5
    staggered_grid[:,1] += y_spacing * 0.5
    X = torch.cat((staggered_grid, t*torch.ones_like(staggered_grid[:,0:1])), dim = 1)
    return variance(model_fn(normalize_P = not is_normalized, subtract_background = subtract_background), P, X).view(sim_config["field_width"], field_height)
#

@app.route('/hmc_burner', methods=['POST'])
def hmc_burner():
    t = flask.request.json["t"]
    subtract_background = flask.request.json["subtract_background"]
    param = torch.tensor(flask.request.json["param"], dtype = torch.float).to("cuda")
    normalized_param = 2 * (param - param_ext[0]) / (param_ext[1] - param_ext[0]) - 1

    center = torch.tensor(flask.request.json["center"], device = "cuda")
    spec = form_spatial_neighborhood_specification(model_fn(normalize_P = False, subtract_background = subtract_background), normalized_param, t, center, sim_config["neighborhood"]["radius"], 30)
    energy = form_energy(prior, spec, sim_config["neighborhood"]["spec_weight"])

    global chains
    chains = None
    burn = hmc_burn(energy, sim_config["n_chains"], D, hmc_config["burn_in"], hmc_config["n_leapfrog"], hmc_config["step_size"])
    chains = burn.unsqueeze(1)
    return flask.jsonify(["Thumbs up"])
#

@app.route('/hmc_stepper', methods=['POST'])
def hmc_stepper():
    require_var = flask.request.json["require_var"]
    t = flask.request.json["t"]
    subtract_background = flask.request.json["subtract_background"]
    param = torch.tensor(flask.request.json["param"], dtype = torch.float).to("cuda")
    normalized_param = 2 * (param - param_ext[0]) / (param_ext[1] - param_ext[0]) - 1

    center = torch.tensor(flask.request.json["center"], device = "cuda")
    spec = form_spatial_neighborhood_specification(model_fn(normalize_P = False, subtract_background = subtract_background), normalized_param, t, center, sim_config["neighborhood"]["radius"], 30)
    energy = form_energy(prior, spec, sim_config["neighborhood"]["spec_weight"])

    global chains
    steps = hmc_step(energy, chains[:,-1], hmc_config["steps_per_batch"], hmc_config["n_leapfrog"], hmc_config["step_size"])
    chains = torch.concat([chains, steps], dim = 1)

    samples = spec_threshold(spec, collect_in_distribution(steps.view(-1, D)), sim_config["neighborhood"]["spec_weight"])
    print("chains",chains.shape,"steps",steps.shape,"samples",samples.shape)
    samples = (param_ext[:1] + (param_ext[1:] - param_ext[:1]) * (samples + 1) / 2)

    if require_var:
        all_samples = spec_threshold(spec, collect_in_distribution(chains[:,-20:].reshape(-1, D)), sim_config["neighborhood"]["spec_weight"])
        subsample_inds = torch.randint(0, all_samples.shape[0], (30,), device = "cuda")
        subsampled_P = all_samples[subsample_inds]
        field_var = compute_variance(subsampled_P, t, is_normalized = True, subtract_background = subtract_background).cpu().tolist()
    #

    all_data = []
    samples = samples.cpu().tolist()
    for i in range(len(samples)):
        pt = samples[i]
        datum = {}
        for pdx, param_name in enumerate(params):
            datum[param_name] = pt[pdx]
        all_data.append(datum)
    #

    if require_var:
        return flask.jsonify({"samples" : all_data, "field_var" : field_var})
    return flask.jsonify(all_data)
#

@app.route('/density_sampler', methods=['POST'])
def density_sampler():
    energy = form_energy(prior, None, 1.0)

    sim_config["n_chains"] = 1000
    n_iters = 100
    burn_in = 50
    step_size = math.sqrt(1e-4)
    samples = collect_in_distribution(hmc(energy, sim_config["n_chains"], D, burn_in, n_iters, n_leapfrog = 16, step_size = step_size))
    prior_slice = prior(samples).cpu()
    print("prior",prior_slice.mean())
    samples = samples.cpu()

    all_data = []
    p_ext = param_ext.cpu()
    min_t,t_ext = full_domain_ext[0, -1].cpu().item(), (full_domain_ext[1, -1] - full_domain_ext[0, -1]).cpu().item()
    for i in range(samples.shape[0]):
        pt = (p_ext[0] + 0.5*(samples[i] + 1) * (p_ext[1] - p_ext[0])).tolist()
        rho = -prior_slice[i].item()
        datum = {"chain" : i, "s" : 0, "rho" : rho}
        for pdx, param_name in enumerate(params):
            datum[param_name] = pt[pdx]
        datum["time"] = min_t + random.random()*t_ext
        all_data.append(datum)
    #

    return flask.jsonify(all_data)
#

@app.route('/get_metadata', methods=['POST'])
def get_metadata():
    return flask.jsonify({"domain_ext" : domain_ext.cpu().tolist() , "param_ext" : param_ext.cpu().tolist() , "params" : params, "config" : sim_config})
#

@app.route('/get_hmc_config', methods=['POST'])
def get_hmc_config():
    return flask.jsonify(hmc_config)
#

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="path to dataset directory")
    parser.add_argument("--net", type=str, required=True, help="path to directory where network resides")
    parser.add_argument("--simulation_name", type=str, required=True, help="name of simulation")
    parser.add_argument("--step_size", type=float, default=1e-3, help="step size")
    device = "cuda"

    opt = parser.parse_args()

    simulation_name = opt.simulation_name
    experiment = load_things(opt.net, opt.data_dir)
    sim_config = configs[simulation_name]

    sim_data, train_params, test_params = experiment["dataset"], experiment["train_params"], experiment["test_params"]
    model, fim_density = experiment["model"], experiment["fim_density"]
    full_domain_ext, domain_ext, param_ext, params = experiment["full_domain_ext"], experiment["domain_ext"], experiment["param_ext"], experiment["params"]
    Y_scale = experiment["Y_scale"]
    D = train_params.shape[1]

    print("domain ext",domain_ext)
    print("param ext",param_ext)
    print("params",params)
    print("Y scale",Y_scale)

    param_length_scale, fim_length_scale = fim_density.length_scales(param_k = 1, fim_k = 2)
    param_length_scale *= (6.0 if "rt" in opt.net else 3.0)
    ref_prior = form_prior(fim_density, param_length_scale, fim_length_scale)
    prior = form_prior(fim_density, 2*param_length_scale, 1*fim_length_scale)

    app.run(host='127.0.0.1',port=5001)
#