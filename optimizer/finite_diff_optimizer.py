import math
import torch
from torch.optim.sgd import SGD, sgd


class FiniteDiffOptimizer(SGD):
    def __init__(self, outter_params=None, inner_params=None, outter_lr=5e-3, \
            inner_lr=1e-3, alpha=1e-2, momentum=0, dampening=0, weight_decay=0, nesterov=False, **kwargs):

        super(FiniteDiffOptimizer, self).__init__(outter_params, outter_lr, momentum, dampening,
                                     weight_decay, nesterov)

        self.optim_inner = torch.optim.SGD(inner_params, lr=inner_lr)
        self.alpha = alpha
        self.lr = outter_lr

    @torch.no_grad()
    def step(self, closure=None, epoch=0):
        """Performs a single optimization step.

        Args:
            closure (Callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params_with_grad = []
            d_p_list = []
            momentum_buffer_list = []

            has_sparse_grad = self._init_group(group, params_with_grad, d_p_list, momentum_buffer_list)

            # for p in group['params']:
            #     if p.grad is not None:
            #         print(p.grad.max(), p.grad.min())

            sgd(params_with_grad,
                d_p_list,
                momentum_buffer_list,
                weight_decay=group['weight_decay'],
                momentum=group['momentum'],
                lr=group['lr']* 10 / (epoch+10),
                dampening=group['dampening'],
                nesterov=group['nesterov'],
                maximize=group['maximize'],
                has_sparse_grad=has_sparse_grad,
                foreach=group['foreach'])

            # update momentum_buffers in state
            for p, momentum_buffer in zip(params_with_grad, momentum_buffer_list):
                state = self.state[p]
                state['momentum_buffer'] = momentum_buffer

        return loss

    def backward_and_step(self, inner_loss, outter_loss, rebuild_loss, criterion, epoch):
        tau = criterion.tau
        inner_loss.backward()
        self.optim_inner.step()
        with torch.no_grad():
            tau.clip_(0, 1)
            # tau.clip_(0.05, 1-0.05)
            # print(tau)

        if outter_loss is None:
            return

        with torch.no_grad():
            grad_delta_wrt_u, sur_losses = outter_loss
            # print(grad_delta_wrt_u.shape)
            grad_delta_wrt_u[:, :6].clip_(0, 10)
            grad_delta_wrt_u[:, 6:].clip_(-10, 10)

        # print(grad_delta_wrt_u.shape, sur_losses.shape)

        # print_tensor("loss :6", sur_losses[:, :6])
        # print_tensor("loss 6:", sur_losses[:, 6:])

        # loss = torch.nn.functional.relu(sur_losses - tilde_u.data + 1e-5)
        loss = grad_delta_wrt_u * sur_losses
        loss = loss.sum(1)
        loss = loss.mean()
        
        # print_tensor("grad_delta_wrt_u", grad_delta_wrt_u)
        # print_tensor("sur_losses", sur_losses)

        loss += rebuild_loss

        # print(sur_losses.shape, sur_losses[5])

        # print(tau)

        # print('2', sur_losses.max(), sur_losses.min())
        # loss = loss.mean()
        loss.backward()
        self.step(epoch=epoch)

    @torch.no_grad()
    def zero_grad(self, set_to_none: bool = True) -> None:
        self.optim_inner.zero_grad(set_to_none)
        return super().zero_grad(set_to_none)

def print_tensor(name, tensor):
    print(name, tensor.max().item(), tensor.min().item(), tensor.mean().item())
