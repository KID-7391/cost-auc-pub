import torch
import torch.nn as nn


class ECLLoss(nn.Module):
    def __init__(self, num_cost, pos_prior, cost, **kwargs):
        super(ECLLoss, self).__init__()
        self.pos_prior = pos_prior
        self.cost = cost

    def outter_loss(self, pred, target):
        pred_p = pred[target.eq(1)].view(-1, 1)
        pred_n = pred[target.ne(1)].view(-1, 1)
        # loss = (1 - pred_p.mean(dim=0)) * self.pos_prior * self.cost.view(-1) \
        #     + pred_n.mean(dim=0) * (1 - self.pos_prior) * (1 - self.cost.view(-1))
        loss = (1 - pred_p.mean(dim=0)) * self.cost.view(-1) \
            + pred_n.mean(dim=0) * (1 - self.cost.view(-1))

        return loss.mean()

    def inner_loss(self, pred, target):
        return None

    def param_groups(self):
        return None
