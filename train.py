import os
import sys
sys.path.append(os.getcwd())

import copy
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from dataloaders import get_datasets, get_data_loaders, _POSITIVE_PRIOR
from losses import get_loss_fn
from models import generate_net
from metrics import CostAUCMetric
from optimizer import get_optimizer
from utils import Recorder, load_json, set_seed


class Trainer(object):
    def __init__(self, dataset=None, model=None, method=None, cost=None, update_args={}) -> None: 
        self.args = load_json(dataset, model, method, cost, update_args)
        self.recoder = Recorder(self.args)
        self.args.dataset_type = dataset
        self.args.model_type = model

        set_seed(self.args.training.seed)

    def _cost(self, num_cost, dataset=None):
        torch.manual_seed(self.args.training.seed)
        torch.cuda.manual_seed(self.args.training.seed)
        params = self.args.cost.cost_params
        params["num_cost"] = num_cost
        return getattr(self, "_cost_" + self.args.cost.type)(**params, dataset=dataset)

    def _cost_normal(self, num_cost, mean=0.5, std=0.4, min=0.001, max=0.999, **kwargs):
        # cost = torch.normal(mean, std, (1, num_cost)).cuda()
        # return torch.clip(cost, min, max)
        from torch.nn.init import trunc_normal_
        cost = torch.zeros((1, num_cost)).cuda()
        trunc_normal_(cost, mean, std, min, max)
        return cost

    def _cost_uniform(self, num_cost, min=0.001, max=0.999, **kwargs):
        cost = torch.zeros((1, num_cost)).cuda()
        cost.uniform_(min, max)
        return cost

    def _cost_exponential(self, num_cost, lambd, min=0.001, max=0.999, **kwargs):
        cost = torch.zeros((1, num_cost)).cuda()
        cost.exponential_(lambd)
        return torch.clip(cost, min, max)

    def _cost_dataset(self, dataset, **kwargs):
        return torch.tensor(dataset.get_cost()).cuda().view(1, -1)

    def run(self):
        args = self.args
        train_set, val_set, test_set = get_datasets(args.dataset)
        train_loader, val_loader, test_loader = get_data_loaders(
            train_set,
            val_set,
            test_set,
            self.args.training.train_batch_size,
            self.args.training.test_batch_size,
            rpos=args.dataset.rpos,
            rneg=args.dataset.rneg,
        )

        model = generate_net(self.args.model).cuda()

        # define loss and optimizer
        cost = self._cost(50, train_set)
        num_cost = cost.shape[-1]
        pos_prior = _POSITIVE_PRIOR[args.dataset_type]

        # loss function & optimizer
        criterion = get_loss_fn(args.training.loss_type, \
            num_cost, pos_prior, cost, **args.training.loss_params).cuda()

        optimizer = get_optimizer(args.training.optimizer_type,    
            [{'params': model.parameters(), 'clip': (-1, 1)}],
            criterion.param_groups(),
            **args.training.optimizer_params
        )

        # evaluation metrics
        metrics = CostAUCMetric(500, pos_prior, self._cost(500, train_set).cpu().detach().numpy())

        self.best_perf, self.best_model = -1, None
        for epoch in range(args.training.num_epoch):
            self.train_epoch(model, train_loader, criterion, optimizer, epoch)
            # self.validate(model, train_loader, metrics, epoch)
            self.validate(model, val_loader, metrics, epoch)
            # self.validate(model, test_loader, metrics, epoch)

        if self.args.dataset_type == "jane-street":
            self.recoder.save(['WAUC', 'WAUC_hat', 'Profit', 'AUC'], 'val_res')
        else:
            self.recoder.save(['WAUC', 'WAUC_hat', 'COST', 'AUC'], 'val_res')
        self.recoder.clear()

        # calculate parial auc on testset 
        self.test(model, test_loader, metrics, epoch)

    def train_epoch(self, model, train_loader, criterion, optimizer, epoch):
        model.train()

        for i, (feat, lbl, idx) in enumerate(train_loader):
            optimizer.zero_grad()
            if self.args.dataset_type == "jane-street":
                feat = feat[0]
                feat = feat.cuda()
                out, feat_rebuild = model(feat, True)
                rebuild_loss = ((feat_rebuild - feat)**2).mean()
            else:
                out = model(feat.cuda())
                rebuild_loss = 0.0

            out = torch.sigmoid(out)
            lbl = lbl.cuda().float()
            inner_loss = criterion.inner_loss(out, lbl)
            if (i+1) % self.args.training.outter_update_iter == 0:
                outter_loss = criterion.outter_loss(out, lbl)
            else:
                outter_loss = None

            optimizer.backward_and_step(inner_loss, outter_loss, 1*rebuild_loss, criterion, epoch)

    def get_prediction_dataset(self, model, dataloader):
        model.eval()
        preditions = np.array([])
        labels = np.array([])

        if self.args.dataset_type == "jane-street":
            weights = np.array([])
            resps = np.array([])
            dates = np.array([], dtype=np.int32)
            for i, (feat, weight, resp, date, lbl, idx) in enumerate(dataloader):
                out = torch.sigmoid(model(feat.cuda()))
                lbl = lbl.detach().numpy().reshape((-1, ))
                pred = out.cpu().detach().numpy().reshape((-1, ))
                preditions = np.hstack([preditions, pred])
                labels = np.hstack([labels, lbl])
                weights = np.hstack([weights, weight])
                resps = np.hstack([resps, resp])
                dates = np.hstack([dates, date])
            return preditions, labels, weights, resps, dates
        else:
            for i, (img, lbl, idx) in enumerate(dataloader):
                out = torch.sigmoid(model(img.cuda()))
                lbl = lbl.detach().numpy().reshape((-1, ))
                pred = out.cpu().detach().numpy().reshape((-1, ))
                preditions = np.hstack([preditions, pred])
                labels = np.hstack([labels, lbl])

            preditions, labels = interpolate(preditions, labels)

            return preditions, labels, None, None, None

    def validate(self, model, val_loader, metrics, epoch):
        # record instances' prediction and label of val set
        val_pred, val_label, val_weight, val_resp, val_date = self.get_prediction_dataset(model, val_loader)

        # calculate the metric of model
        metrics.solve_tau(val_pred, val_label)
        wauc_hat = metrics.wauc_hat(val_pred, val_label)
        wauc = metrics.wauc(val_pred, val_label)
        auc = roc_auc_score(val_label, val_pred)

        self.recoder.record('WAUC', epoch, wauc)
        self.recoder.record('WAUC_hat', epoch, wauc_hat)
        self.recoder.record('AUC', epoch, auc)
        if self.args.dataset_type == "jane-street":
            profit = metrics.profit(val_pred, val_weight, val_resp, val_date)
            self.recoder.record('Profit', epoch, profit)
            print('epoch:{} val wauc:{}, wauc hat:{}, profit:{}, auc:{}'.format(epoch, wauc, wauc_hat, profit, auc))
        else:
            cost = metrics.cost(val_pred, val_label)
            self.recoder.record('COST', epoch, cost)
            print('epoch:{} val wauc:{}, wauc hat:{}, cost:{}, auc:{}'.format(epoch, wauc, wauc_hat, cost, auc))

        # choose the best model and apply the parameters
        if wauc > self.best_perf:
            self.best_perf = wauc
            self.best_model = copy.deepcopy(model.state_dict())

    def test(self, model, test_loader, metrics, epoch):
        # record instances' prediction and label of test set
        model.load_state_dict(self.best_model)
        test_pred, test_label, test_weight, test_resp, test_date = self.get_prediction_dataset(model, test_loader)

        # calculate the metric of model
        metrics.solve_tau(test_pred, test_label)
        wauc = metrics.wauc(test_pred, test_label)
        wauc_hat = metrics.wauc_hat(test_pred, test_label)
        auc = roc_auc_score(test_label, test_pred)

        self.recoder.record('WAUC', 0, wauc)
        self.recoder.record('WAUC_hat', 0, wauc_hat)
        self.recoder.record('AUC', 0, auc)
        
        if self.args.dataset_type == "jane-street":
            profit = metrics.profit(test_pred, test_weight, test_resp, test_date)
            self.recoder.record('Profit', 0, profit)
            self.recoder.save(['WAUC', 'WAUC_hat', 'Profit', 'AUC'], 'test_res')
            print('test wauc:{}, wauc hat:{}, profit:{}, auc:{}'.format(wauc, wauc_hat, profit, auc))
        else:
            cost = metrics.cost(test_pred, test_label)
            self.recoder.record('COST', 0, cost)
            self.recoder.save(['WAUC', 'WAUC_hat', 'COST', 'AUC'], 'test_res')
            print('test wauc:{}, wauc hat:{}, cost:{}, auc:{}'.format(wauc, wauc_hat, cost, auc))

def interpolate(pred, target):
    # return pred, target
    
    pred_p = pred[target==1].reshape(-1)
    pred_p.sort()
    pred_n = pred[target!=1].reshape(-1)
    pred_n.sort()

    pred_p_intp, pred_n_intp = [pred_p], [pred_n]
    for alpha in np.linspace(0, 1, 100):
        pred_p_intp.append(alpha * pred_p[1:] + (1 - alpha) * pred_p[:-1])
        pred_n_intp.append(alpha * pred_n[1:] + (1 - alpha) * pred_n[:-1])
    pred_p = np.concatenate(pred_p_intp)
    pred_n = np.concatenate(pred_n_intp)

    pred = np.concatenate([pred_p, pred_n])
    target = np.concatenate([np.ones(len(pred_p)), np.zeros(len(pred_n))])

    return pred, target


def main(dataset, model, method, cost, search_hyperparams={}, device_id="0"):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)
    trainer = Trainer(dataset, model, method, cost, search_hyperparams)
    trainer.run()


if __name__ == '__main__':
    main("tiny-imagenet-200-1", "resnet18", "WAUC-FiniteDiff-Logistic", "exponential-0.5", device_id=sys.argv[1])
    # main("tiny-imagenet-200-1", "resnet18", "WAUC-Gau", "normal-0.5", device_id=sys.argv[1])

    # main("tiny-imagenet-200-1", "resnet18", "AUC-Exp", "normal-0.5", device_id=sys.argv[1])
    # main("cifar-10-long-tail-1", "resnet18", "WAUC-FiniteDiff-Logistic", "uniform-0.1-0.6", device_id=sys.argv[1])
    # main("cifar-10-long-tail-1", "resnet18", "BCE", "normal-0.3", device_id=sys.argv[1])

    # main("jane-street", "DAE", "WAUC-FiniteDiff-Logistic", "jane-street", device_id=sys.argv[1])
    # main("jane-street", "DAE", "WAUC-Log", "jane-street", device_id=sys.argv[1])
    # main("jane-street", "DAE", "AUC-Sq", "jane-street", device_id=sys.argv[1])
    # main("jane-street", "DAE", "WAUC-Log", "jane-street", device_id=sys.argv[1])
