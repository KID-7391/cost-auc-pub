__copyright__ = 'Shilong Bao'
__email__ = 'baoshilong@iie.ac.cn'

import torch
from torch.optim import SGD
from torch.optim.optimizer import Optimizer


class MinMaxPAUCOptimizer(Optimizer):

    def __init__(self, 
                outter_params=None, inner_params=None, lr=1e-3,
                momentum=0.,
                dampening=0.,
                nesterov=False,
                weight_decay = 0., 
                clip_value = 5.0,
                **kwargs):

        assert inner_params is not None, 'Found no inner variable!'

        '''
        The SGD optimization for Min-Max Partial AUC, including OPAUC and TPAUC. 

        args:
            params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups

            lr (float): learning rate
            weight_decay (float): regularizer weights
            clip_value (float): to clip gradient
            epoch_to_opt: 
            a (tensor): reformulation weights a
            b (tensor): reformulation weights b
        
        The other args stay the same with SGD in pytorch
        '''
        
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            clip_value = clip_value,
            momentum=momentum,
            dampening=dampening,
            nesterov=nesterov
        )

        super(MinMaxPAUCOptimizer, self).__init__(outter_params+inner_params, defaults=defaults)

    def __setstate__(self, state):
        super(MinMaxPAUCOptimizer, self).__setstate__(state)
        for group in self.param_groups:
            group.setdefault('nesterov', False)

    @torch.no_grad()
    def step(self):
        """Performs a single optimization step.
        
        args:
            epoch (int): the current epoch of optimization
        """
        for group in self.param_groups:
            
            weight_decay = group['weight_decay']
            momentum = group['momentum']
            dampening = group['dampening']
            nesterov = group['nesterov']
            lr = group['lr']
            clip_value = group['clip_value']

            for p in group['params']:

                if p.grad is None:
                    continue

                d_p = p.grad

                if d_p.is_sparse:
                    raise RuntimeError('does not support sparse gradients !!!')
                
                if weight_decay != 0:
                    d_p = d_p.add(p, alpha=weight_decay)
                
                if momentum != 0:
                    param_state = self.state[p]

                    if 'momentum_buffer' not in param_state:
                        buf = param_state['momentum_buffer'] = torch.clone(d_p).detach()
                    else:
                        buf = param_state['momentum_buffer']
                        buf.mul_(momentum).add_(d_p, alpha=1 - dampening)
                    if nesterov:
                        d_p = d_p.add(buf, alpha=momentum)
                    else:
                        d_p = buf 
                
                # clip the gradient
                d_p = torch.clamp(d_p, -clip_value, clip_value)

                if 'name' in group.keys() and group['name'] == 'max':
                    p.data.add_(d_p, alpha=lr)
                else:
                    p.data.add_(d_p, alpha=-lr)

    def backward_and_step(self, inner_loss, outter_loss, rebuild_loss, criterion, epoch):
        outter_loss += rebuild_loss
        outter_loss.backward()
        return self.step()
