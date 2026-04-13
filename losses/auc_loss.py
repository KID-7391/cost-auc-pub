import torch
import torch.nn as nn
import math
from abc import abstractmethod


class _AUCBaseLoss(nn.Module):
    def __init__(self, gamma):
        super(_AUCBaseLoss,self).__init__()
        self.gamma = gamma

    @abstractmethod
    def _surrogate_loss(self, pred_p, pred_n):
        pass

    def outter_loss(self, pred, target):
        pred_p = pred[target.eq(1)].reshape(-1, 1)
        pred_n = pred[target.ne(1)].reshape(1, -1)
        loss = self._surrogate_loss(pred_p - pred_n).mean()

        return loss

    def inner_loss(self, pred, target):
        return None
    
    def param_groups(self):
        return None


class AUCExpLoss(_AUCBaseLoss):
    def __init__(self, num_cost, pos_prior, cost, gamma=1, **kwargs):
        super(AUCExpLoss, self).__init__(gamma)

    def _surrogate_loss(self, score_diff):
        return torch.exp(- self.gamma * score_diff)


class AUCSquareLoss(_AUCBaseLoss):
    def __init__(self, num_cost, pos_prior, cost, gamma=1, **kwargs):
        super(AUCSquareLoss, self).__init__(gamma)

    def _surrogate_loss(self, score_diff):
        return torch.square(self.gamma - score_diff)
