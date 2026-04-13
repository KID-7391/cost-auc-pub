import torch
import torch.nn as nn
import math
from abc import abstractmethod


class _WAUCBaseLoss(nn.Module):
    def __init__(self, num_cost, pos_prior, cost, const, beta=0.5):

        super(_WAUCBaseLoss,self).__init__()
        self.beta = beta
        self.pi = pos_prior
        self.c = cost
        self.const = const

        # optimzation variable
        # self.tau = torch.linspace(0.1, 0.9, num_cost).unsqueeze(0).cuda()
        self.tau = torch.linspace(0, 1.0, num_cost).unsqueeze(0).cuda()
        self.tau.requires_grad = True

    @abstractmethod
    def _tpr_fn(self, pred, target):
        pass

    @abstractmethod
    def _delta_fpr_fn(self, pred, target):
        pass

    def outter_loss(self, pred, target):
        
        # print(self.tau.view(-1))
        tau = self.tau
        tpr = self._tpr_fn(pred, target, tau)
        delta_fpr = self._delta_fpr_fn(pred, target, tau)
        # delta_fpr = delta_fpr / delta_fpr.sum(dim=0, keepdim=True)

        # print(pred.mean().item(), pred.max().item(), pred.min().item())

        pred_p = pred[target.eq(1)].reshape((-1, 1))
        pred_n = pred[target.ne(1)].reshape((-1, 1))
        # score_diff = pred_p.view(-1, 1) - pred_n.view(1, -1)

        # return torch.exp(- 0.5 * score_diff).mean() + 0*self.tau.mean()

        return - torch.log(pred_p * self.beta + 1e-6).mean() - torch.log((1 - pred_n) * self.beta + 1e-6).mean() + self.tau.mean()

    def inner_loss(self, pred, target):
        pred_p = pred[target.eq(1)].reshape((-1, 1))
        pred_n = pred[target.ne(1)].reshape((-1, 1))

        pos = torch.mean(self.c * torch.mean(1-1/(1+torch.exp(-self.beta*(pred_p-self.tau))),dim=0))
        neg = torch.mean((1-self.c) * torch.mean(1/(1+torch.exp(-self.beta*(pred_n-self.tau))),dim=0))
        return pos + neg

    def param_groups(self):
        return [{'params': self.tau}]


class WAUCGauLoss(_WAUCBaseLoss):
    def __init__(self, num_cost, pos_prior, cost, const=2, beta=1, **kwargs):
        super(WAUCGauLoss, self).__init__(num_cost, pos_prior, cost, const, 10/(10+beta))
        # super(WAUCGauLoss, self).__init__(num_cost, pos_prior, cost, const, beta)

    def _tpr_fn(self, pred, target, tau):
        pred_p = pred[target.eq(1)].reshape((-1, 1))
        pred_n = pred[target.ne(1)].reshape((-1, 1))
        # tau = torch.cat([self.tau, pred_n.view(1, -1)], dim=1)
        return torch.mean(torch.exp(self.beta*(pred_p - tau)), dim=0)

        # return torch.mean(1/(1+torch.exp(-self.beta*(pred_p-tau))), dim=0)

    def _delta_fpr_fn(self, pred, target, tau):
        pred_p = pred[target.eq(1)].reshape((-1, 1))
        pred_n = pred[target.ne(1)].reshape((-1, 1))
        # tau = torch.cat([self.tau, pred_p.view(1, -1)], dim=1)
        return - self.beta * torch.mean(torch.exp(self.beta*(pred_n - tau)), dim=0)

        # return torch.mean(1/(1+torch.exp(self.beta*(pred_n-self.tau))), dim=0)
        # return torch.mean(torch.exp(-torch.square(torch.clip(pred_n-tau, 0)/self.h)), dim=0)


class WAUCLogLoss(_WAUCBaseLoss):
    def __init__(self, num_cost, pos_prior, cost, const=0, beta=1.0, **kwargs):
        super(WAUCLogLoss, self).__init__(num_cost, pos_prior, cost, const, beta)

    def _tpr_fn(self, pred, target, tau):
        pred_p = pred[target.eq(1)].reshape((-1, 1))
        return torch.mean(1 / (1 + torch.exp(-self.beta*(pred_p - tau))), dim=0)
        # return torch.mean(1/(1+torch.exp(-self.beta*(pred_p-self.tau))), dim=0)

    def _delta_fpr_fn(self, pred, target, tau):
        pred_p = pred[target.eq(1)].reshape((-1, 1))
        pred_n = pred[target.ne(1)].reshape((-1, 1))
        
        # print((pred_p-tau).max().item(), (pred_p-tau).min().item(), (pred_n-tau).max().item(), (pred_n-tau).min().item())
        
        sg = 1 / (1 + torch.exp(-self.beta*(pred_n - tau)))
        return -self.beta * torch.mean(sg * (1 - sg), dim=0)
