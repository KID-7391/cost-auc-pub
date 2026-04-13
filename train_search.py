import copy
import os
import sys
sys.path.append(os.getcwd())

from multiprocessing import  Process

from train import main as train_main
from utils import load_search_json


def update_args(args, path, value):
    args_new = copy.deepcopy(args)
    if len(path) > 1:
        args_new[path[0]] = update_args(args[path[0]], path[1:], value)
    else:
        args_new[path[0]] = value
    return args_new

def generate_all_args(args):

    def get_params(args, path):
        res = []
        if isinstance(args, dict):
            for key in args.keys():
                res += get_params(args[key], path + [key])
        elif isinstance(args, list):
            res.append((args, path))
        return res

    params = get_params(args, [])
    args_list = [(args, '')]
    for option,path in params:
        args_list_new = []
        for a, name in args_list:
            if name != '':
                name += '+'
            for value in option:
                args_list_new.append((
                    update_args(a, path, value), 
                    name + path[-1] + '-' + '%f'%value
                ))
        args_list = args_list_new

    args_list_new = []
    for a, name in args_list:
        a.training.additional_hyperparams_name = name
        args_list_new.append(a)

    return args_list_new


def search():
    search_args = load_search_json(sys.argv[1])
    devices = [int(i) for i in sys.argv[2].split(',')]
    num_process = len(devices)
    datasets, models, methods, costs = search_args.datasets, \
        search_args.models, search_args.methods, search_args.costs
    del search_args["datasets"]
    del search_args["models"]
    del search_args["methods"]
    del search_args["costs"]

    experiments = [[]]
    for setup in [datasets, models, methods, costs]:
        _experiments = []
        for exp in experiments:
            _experiments += [exp + [s] for s in setup]
        experiments = _experiments

    args_list = generate_all_args(search_args)
    process_list = []
    for exp in experiments:
        for i, args in enumerate(args_list):
            p = Process(target=train_main, args=(*exp, args, devices[len(process_list)]))
            p.start()
            process_list.append(p)

            if len(process_list) == num_process:
                for p in process_list:
                    p.join()
                process_list = []

    if len(process_list) > 0:
        for p in process_list:
            p.join()
        process_list = []


if __name__ == '__main__':
    search()
