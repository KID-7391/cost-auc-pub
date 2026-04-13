import torch
import torch.nn as nn


class BCELoss(nn.Module):
    def __init__(self, num_cost, pos_prior, cost, **kwargs):
        super(BCELoss, self).__init__()
        self.loss_fn = nn.BCELoss(reduction="none")
        self.cls_weights = torch.tensor([pos_prior, 1]).cuda()
        self.cls_weights *= 2 / self.cls_weights

    def outter_loss(self, pred, target):
        loss = self.loss_fn(pred, target.float())
        # print(self.cls_weights[target.long()])
        # loss *= self.cls_weights[target.long()]
        return loss.mean()

    def inner_loss(self, pred, target):
        return None

    def param_groups(self):
        return None
