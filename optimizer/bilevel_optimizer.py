import math
import torch
from torch.optim import SGD


class BiLevelOptimizer(SGD):
    def __init__(self, outter_params=None, inner_params=None, outter_lr=5e-3, \
            inner_lr=1e-3, momentum=0, dampening=0, weight_decay=0, nesterov=False, **kwargs):

        super(BiLevelOptimizer, self).__init__(outter_params, outter_lr, momentum, dampening,
                                     weight_decay, nesterov)

        self.optim_inner = torch.optim.SGD(inner_params, lr=inner_lr)
        self.Lg1 = 1.297
        self.lr = outter_lr

    @torch.no_grad()
    def step(self, closure=None, grad_f_tau=None, epoch=0):
        """Performs a single optimization step.

        Args:
          closure (callable, optional): A closure that reevaluates the model
              and returns the loss.
        """
        # eta = self.lr / math.sqrt(epoch+1)
        eta = self.lr
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params_with_grad = []
            d_p_list = []
            momentum_buffer_list = []
            for p in group['params']:
                if p.grad is not None:
                    state = self.state[p]
                    params_with_grad.append(p) 
                    add_grad = torch.matmul(state["grad_g_tau_tau"], grad_f_tau.T) * self.Lg1
                    if 'clip' in group.keys():
                        p_grad = torch.clip(p.grad, group['clip'][0], group['clip'][1])
                        add_grad = torch.clip(add_grad * state["grad_g_p_tau"], 
                                          group['clip'][0], group['clip'][1])
                    else:
                        p_grad = p.grad
                        add_grad = add_grad * state["grad_g_p_tau"]
                    add_grad = -1 * add_grad.reshape(p_grad.size())
                    p_grad.add_(add_grad)
                    d_p_list.append(p_grad)
                    if 'momentum_buffer' not in state:
                        momentum_buffer_list.append(None)
                    else:
                        momentum_buffer_list.append(state['momentum_buffer'])

            sgd(params_with_grad,
                d_p_list,
                momentum_buffer_list,
                eta,
                weight_decay=group['weight_decay'],
                momentum=group['momentum'],
                dampening=group['dampening'],
                nesterov=group['nesterov'])

                # update momentum_buffers in state
            for p, momentum_buffer in zip(params_with_grad, momentum_buffer_list):
                    state = self.state[p]
                    state['momentum_buffer'] = momentum_buffer
        return loss

    def backward_and_step(self, inner_loss, outter_loss, rebuild_loss, criterion, epoch):
        tau = criterion.tau

        if outter_loss is None:
            inner_loss.backward()
            self.optim_inner.step()
            with torch.no_grad():
                tau.clip_(0, 1)
            return

        grad_g_tau = torch.autograd.grad(inner_loss, tau, \
            retain_graph=True, create_graph=True)[0]

        grad_g_tau_tau = torch.autograd.grad(grad_g_tau, tau, \
            retain_graph=True, grad_outputs=torch.ones_like(tau))[0]

        for group in self.param_groups:
            for p in group['params']:
                # if p.grad is None:
                #     continue

                state = self.state[p]
                state["grad_g_tau_tau"] = grad_g_tau_tau
                state["grad_g_p_tau"] = torch.autograd.grad(
                    grad_g_tau, p, retain_graph=True, allow_unused=True,
                    grad_outputs=torch.ones_like(tau)
                )[0]
                # print(p.shape, state["grad_g_p_tau"].shape)

        outter_loss += rebuild_loss
        outter_loss.backward()
        self.step(grad_f_tau=tau.grad, epoch=epoch)


    @torch.no_grad()
    def zero_grad(self, set_to_none: bool = True) -> None:
        self.optim_inner.zero_grad(set_to_none)
        return super().zero_grad(set_to_none)


def sgd(params,
        d_p_list,
        momentum_buffer_list,
        lr,
        weight_decay,
        momentum,
        dampening,
        nesterov):
    r"""Functional API that performs SGD algorithm computation.

    See :class:`~torch.optim.SGD` for details.
    """
    for i, param in enumerate(params):

        d_p = d_p_list[i]
        if weight_decay != 0:
            d_p = d_p.add(param, alpha=weight_decay)

        if momentum != 0:
            buf = momentum_buffer_list[i]

            if buf is None:
                buf = torch.clone(d_p).detach()
                momentum_buffer_list[i] = buf
            else:
                buf.mul_(momentum).add_(d_p, alpha=1 - dampening)

            if nesterov:
                d_p = d_p.add(buf, alpha=momentum)
            else:
                d_p = buf

        param.add_(d_p, alpha=-lr)
