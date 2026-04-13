import torch
from torch.optim import SGD


class SGDOptimizer(SGD):
    def __init__(self, outter_params=None, inner_params=None, lr=5e-3, \
            momentum=0, dampening=0, weight_decay=0, nesterov=False, **kwargs):

        super(SGDOptimizer, self).__init__(outter_params, lr, momentum, dampening,
                                     weight_decay, nesterov)

    @torch.no_grad()
    def backward_and_step(self, inner_loss, outter_loss, rebuild_loss, criterion, epoch):
        outter_loss += rebuild_loss
        outter_loss.backward()
        return super().step()
