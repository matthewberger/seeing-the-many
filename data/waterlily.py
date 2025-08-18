import torch
import numpy as np

import os
import json

from typing import Callable, Tuple, Optional
from torchtyping import TensorType

class WaterLilySim:
    def __init__(self, data_dir : str, data_seed : int, n_train : int, n_sims : int = 1000) -> None:
        self.data_dir = data_dir
        self.data_seed = data_seed
        self.n_train = n_train
        self.n_sims = n_sims

        self.param_info = json.load(open(os.path.join(data_dir,"param_info.json"), "r"))

        data_generator = torch.Generator()
        data_generator.manual_seed(self.data_seed)
        all_inds = torch.randperm(self.n_sims, generator = data_generator)
        self.train_sims = all_inds[:n_train]
        self.test_sims = all_inds[n_train:]

        self.domain_exts,self.res_t = None,None
        self.train_params = []
        for sdx in self.train_sims:
            sim_dir = os.path.join(data_dir,"sim_"+"{0:06d}".format(sdx))
            metadata = json.load(open(os.path.join(sim_dir,"metadata.json"), "r"))
            param_vals = torch.tensor([metadata[param_name] for param_name in self.param_info], dtype = torch.float)
            self.train_params.append(param_vals)
            if self.domain_exts is None:
                self.domain_exts = torch.tensor([[1, metadata["res_x"]], [1, metadata["res_y"]], [0, metadata["T"]]], dtype = torch.float).T
                self.res_t = metadata["res_t"]
            #
        #
        self.train_params = torch.stack(self.train_params, dim=0)
        self.param_exts = torch.stack((self.train_params.min(dim=0)[0], self.train_params.max(dim=0)[0]), dim=0)
        self.param_D = self.param_exts.shape[1]
        # self.train_params = self.param_exts[:1] + (self.param_exts[1:] - self.param_exts[:1])*torch.rand(self.train_params.shape[0], self.param_D)

        self.test_params = []
        for sdx in self.test_sims:
            sim_dir = os.path.join(data_dir,"sim_"+"{0:06d}".format(sdx))
            metadata = json.load(open(os.path.join(sim_dir,"metadata.json"), "r"))
            param_vals = torch.tensor([metadata[param_name] for param_name in self.param_info], dtype = torch.float)
            self.test_params.append(param_vals)
        #
        self.test_params = torch.stack(self.test_params, dim=0)
    #

    def get_metadata(self, i : int) -> list:
        sim_dir = os.path.join(self.data_dir,"sim_"+"{0:06d}".format(i))
        return json.load(open(os.path.join(sim_dir,"metadata.json"), "r"))
    #

    def get_train_field(self, idx : int, Y_transform : Callable[[torch.tensor], torch.tensor] = lambda y : y, P_scale : float = 1.0, normalize_P : bool = True) -> Tuple[TensorType["1", "sims"], TensorType["points", "coord"], TensorType["points", "vec"]]:
        param = self.train_params[idx]
        sim_data = self.load_sim_field(self.train_sims[idx])
        X = self.normalize_coords(sim_data[:,:3])
        P = P_scale*self.normalize_params(param.unsqueeze(0)) if normalize_P else P_scale*param.unsqueeze(0)
        Y = Y_transform(sim_data[:,3:])
        return P, X, Y
    #

    def get_test_field(self, idx : int, Y_transform : Callable[[torch.tensor], torch.tensor] = lambda y : y, P_scale : float = 1.0, normalize_P : bool = True) -> Tuple[TensorType["1", "sims"], TensorType["points", "coord"], TensorType["points", "vec"]]:
        param = self.test_params[idx]
        sim_data = self.load_sim_field(self.test_sims[idx])
        X = self.normalize_coords(sim_data[:,:3])
        P = P_scale*self.normalize_params(param.unsqueeze(0)) if normalize_P else P_scale*param.unsqueeze(0)
        Y = Y_transform(sim_data[:,3:])
        return P, X, Y
    #

    def load_sim_field(self, sim_id : int) -> TensorType["points", "inout"]:
        sim_dir = os.path.join(self.data_dir,"sim_"+"{0:06d}".format(sim_id))
        raw_sim_data = torch.stack([torch.from_numpy(np.load(os.path.join(sim_dir,"vecs_"+"{0:06d}".format(tdx+2)+".npy"))) for tdx in range(self.res_t-1)], dim=0)
        sim_data = raw_sim_data.view(-1, raw_sim_data.shape[-1])
        return sim_data
    #

    def normalize_coords(self, X : TensorType["points", "coord"]) -> TensorType["points", "coord"]:
        return 2*((X - self.domain_exts[:1]) / (self.domain_exts[1:]-self.domain_exts[:1])) - 1
    #

    def normalize_params(self, P : TensorType["sims", "param"]) -> TensorType["sims", "param"]:
        return 2*((P - self.param_exts[:1])/(self.param_exts[1:] - self.param_exts[:1])) - 1
    #

    def data_sampler(self, t_subsample : Optional[int] = None, Y_transform  = lambda y : y, max_samples : int = 2e7, clear : bool = False) -> Optional[Callable[[int, bool], Tuple[TensorType["sims", "param"], TensorType["sims", "points", "coord"], TensorType["sims", "points", "vec"]]]]:
        if clear:
            print("clearing training data...")
            del self.train_data
            return None
        #

        print("loading training data...")
        subsample = int(max_samples) // self.n_train
        for i in range(self.train_sims.shape[0]):
            sim_id = self.train_sims[i]
            sim_dir = os.path.join(self.data_dir,"sim_"+"{0:06d}".format(sim_id))
            t_inds = [t for t in range(self.res_t-1)] if t_subsample is None else [t.item() for t in torch.randperm(self.res_t-1)[:t_subsample]]
            sim_data = torch.cat([torch.from_numpy(np.load(os.path.join(sim_dir,"vecs_"+"{0:06d}".format(tdx+2)+".npy"))) for tdx in t_inds], dim=0)

            if i == 0:
                self.train_data = torch.zeros(self.train_sims.shape[0]*subsample, sim_data.shape[-1])
                print("subsample",subsample,sim_data.shape)
            #
            subsampled_inds = torch.randint(0, sim_data.shape[0], (subsample,))
            self.train_data[i*subsample:(i+1)*subsample] = sim_data[subsampled_inds]
        #
        print("... done loading training data",self.train_data.shape)

        def sampler(batch_size : int, n_params : int, normalize_params : bool = False, retrieve_param_inds : bool = False) -> Tuple[TensorType["sims", "param"], TensorType["sims", "points", "coord"], TensorType["sims", "points", "vec"]]:
            B = batch_size // n_params
            param_sampled = torch.randperm(self.n_train)[:n_params]
            param_inds = subsample*param_sampled.unsqueeze(1) * torch.ones(1, B, dtype = torch.int32)
            sample_inds = torch.randint(0, subsample, (n_params, B), dtype = torch.int32)
            rand_inds = (param_inds + sample_inds).ravel()
            batch = self.train_data[rand_inds].view(n_params, B, -1)

            X = self.normalize_coords(batch[...,:3])
            Y = Y_transform(batch[...,3:5])
            if retrieve_param_inds:
                P = param_sampled
            else:
                P = self.normalize_params(self.train_params[param_sampled]) if normalize_params else self.train_params[param_sampled]
            #

            return P, X, Y
        #

        return sampler
    #
#