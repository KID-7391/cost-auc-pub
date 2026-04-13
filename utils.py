import pandas as pd
import torch
import json
import copy
import os
import numpy as np
import random
from torch import distributed as dist
from easydict import EasyDict as edict


def update_args(args, args_update):
    args_new = copy.deepcopy(args)
    if isinstance(args_update, dict):
        for key in args_update.keys():
            if key in args:
                args_new[key] = update_args(args[key], args_update[key])
            else:
                args_new[key] = args_update[key]
        return args_new
    else:
        return args_update


class Recorder(object):
    def __init__(self, args):
        self.args = args
        self.root = os.path.join(
            args.training.save_path, 
            args.dataset.dataset_name,
            args.model.model_type,
            self.args.cost.cost_name
        )
        self.name = os.path.join(args.training.method_name, \
            args.training.additional_hyperparams_name + '_seed-' + str(args.training.seed))
        if not os.path.exists(os.path.join(self.root, args.training.method_name)):
            os.makedirs(os.path.join(self.root, args.training.method_name))
        
        with open(os.path.join(self.root, self.name + '_config.json'), 'w') as f:
            f.write(json.dumps(args, indent=4))

        self.metrics = {}

    def record(self, metrics_name, index, metrics):
        if metrics_name not in self.metrics:
            self.metrics[metrics_name] = ([index,], [metrics,])
        else:
            self.metrics[metrics_name][0].append(index)
            self.metrics[metrics_name][1].append(metrics)

    def save(self, metrics_names, name):
        save_dir = os.path.join(self.root, self.name + '_%s.csv'%name)
        data = pd.DataFrame(index=self.metrics[metrics_names[0]][0])
        for metrics_name in metrics_names:
            data[metrics_name] = self.metrics[metrics_name][1]
        data.to_csv(save_dir)

    def clear(self):
        self.metrics = {}

    def save_model(self, state_dict):
        torch.save(state_dict, os.path.join(self.root, self.name + '_best_model.pth'))


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)


def load_param(method, dataset, TPR, FPR):
    if TPR == 1:
        metric = 'OPAUC'
    else:
        metric = 'TPAUC'
    with open('trained_models/{}/{}_{}/{}.json'.format(dataset, metric, FPR, method), 'r') as f:
        args = json.load(f)
        return args

def load_search_json(file_path):
    with open(file_path, 'r') as f:
        args = json.load(f)
        args = edict(args)
    
    return args

def load_json(dataset=None, model=None, method=None, cost=None, args_update={}):
    with open('configs/base_config.json', 'r') as f:
        args = json.load(f)
        args = edict(args)

    if dataset is not None:
        with open('configs/datasets/%s.json'%dataset, 'r') as f:
            args.dataset = update_args(args.dataset, json.load(f))

    if model is not None:
        with open('configs/models/%s.json'%model, 'r') as f:
            args.model = update_args(args.model, json.load(f))

    if method is not None:
        with open('configs/methods/%s.json'%method, 'r') as f:
            args.training = update_args(args.training, json.load(f))

    if cost is not None:
        with open('configs/costs/%s.json'%cost, 'r') as f:
            args.cost = update_args(args.cost, json.load(f))

    args = update_args(args, args_update)

    print(args)

    return args
