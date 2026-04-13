# TKDE 2023 & NeurIPS 2021

import torch
import torch.nn as nn


class HyberLoss(nn.Module):
    def __init__(self, num_cost, pos_prior, cost, **kwargs):
        super(HyberLoss, self).__init__()
        self.pos_prior = pos_prior
        self.cost = cost

    def outter_loss(self, pred, target):
        target = target.view(-1)
        pred = pred.view(-1, 1)
        cost = self.cost.view(1, -1)
        eps = 1e-3

        adjusted_pred = torch.stack([
            (1 - pred) / (cost+eps), pred / (1-cost+eps)
        ], dim=2)
        adjusted_pred_p = adjusted_pred[target.eq(1)]
        adjusted_pred_n = adjusted_pred[target.ne(1)]

        loss_p = - torch.log(eps + adjusted_pred_p[:,:,1] / adjusted_pred_p.sum(2))
        loss_p = loss_p.mean(1)
        loss_n = - torch.log(eps + adjusted_pred_n[:,:,0] / adjusted_pred_n.sum(2))
        loss_n = loss_n.mean(1)

        loss = (loss_p.sum(0) + loss_n.sum(0)) / len(pred)

        return loss

    def inner_loss(self, pred, target):
        return None

    def param_groups(self):
        return None
