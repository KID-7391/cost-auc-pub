import torch
import torch.nn as nn
from abc import abstractmethod


class _CSBaseLoss(nn.Module):
    def __init__(self, num_cost, pos_prior, cost, gamma, **kwargs):
        super(_CSBaseLoss, self).__init__()
        self.pos_prior = pos_prior
        self.cost = cost
        self.gamma = gamma

    @abstractmethod
    def _surrogate_loss(self, score):
        pass

    def outter_loss(self, pred, target):
        pred_p = pred[target.eq(1)].view(-1, 1)
        pred_n = pred[target.ne(1)].view(-1, 1)
        cost = self.cost.view(1, -1)
        phi = self._surrogate_loss

        loss_p = cost * phi(pred_p) + (1 - cost) * phi(-(1 - pred_p))
        loss_n = (1 - cost) * phi(1 - pred_n) + cost * phi(-pred_n)

        loss = (loss_p.sum(0) + loss_n.sum(0)) / len(pred)
        loss = loss.mean()

        return loss

    def inner_loss(self, pred, target):
        return None

    def param_groups(self):
        return None

class CSExpLoss(_CSBaseLoss):
    def __init__(self, num_cost, pos_prior, cost, gamma, **kwargs):
        super(CSExpLoss, self).__init__(num_cost, pos_prior, cost, gamma)

    def _surrogate_loss(self, score):
        return torch.exp(-score / self.gamma)


class CSSquareLoss(_CSBaseLoss):
    def __init__(self, num_cost, pos_prior, cost, gamma, **kwargs):
        super(CSSquareLoss, self).__init__(num_cost, pos_prior, cost, gamma)

    def _surrogate_loss(self, score):
        return torch.square(self.gamma - score)
