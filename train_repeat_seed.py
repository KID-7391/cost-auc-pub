import copy
import os
import sys
sys.path.append(os.getcwd())

from multiprocessing import  Process

from train import main as train_main
from utils import load_search_json
from gather_results import gather


def run_repeat_seed(root='./save'):
    best_hp_params = gather(root="./save", ext='_seed-7_val_res.csv')
    best_hp_params = {k:v for k,v in best_hp_params.items() if "WAUC-FiniteDiff-Logistic" in v[2]}
    # best_hp_params = {k:v for k,v in best_hp_params.items() if "cifar-10-long-tail-1" in v[0]}
    keys = list(best_hp_params.keys())
    best_files = [best_hp_params[key][2] for key in keys]
    best_files = [f.replace('_config.json', '_seed-7_config.json') for f in best_files]

    args_list, experiments = [], []
    for bf, key in zip(best_files, keys):
        args = load_search_json(bf)
        for seed in [7, 42, 13, 0, 19190817]:

            # if os.path.exists(bf.replace('_seed-7_config.json', '_seed-%d_test_res.csv'%seed)):
            #     continue

            args.training.seed = seed
            args.training.save_path = root
            args.training.loss_params.num_sur_fn = 8
            args.training.optimizer_params.outter_lr = 1e-3
            args_list.append(copy.deepcopy(args))
            experiments.append(list(key)[:4])

    devices = [int(i) for i in sys.argv[2].split(',')]
    num_process = len(devices)

    process_list = []
    for i, args in enumerate(args_list):
        p = Process(target=train_main, args=(*experiments[i], args, devices[len(process_list)]))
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
    datasets = sys.argv[1].split(',')

    for dataset in datasets:
        run_repeat_seed(root='./save/%s'%dataset)
