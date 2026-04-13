import torch
import torch.nn as nn
import math
from abc import abstractmethod
from torch.autograd.functional import jacobian
from torch.func import jacrev


class _WAUCFiniteDiffBaseLoss(nn.Module):
    def __init__(self, num_cost, pos_prior, cost, num_sur_fn, num_pert, step=0.001, gamma=1e-2):

        super(_WAUCFiniteDiffBaseLoss, self).__init__()
        self.pi = pos_prior

        cost = cost.view(-1)
        num_cost = len(cost)

        self.c = cost
        self.num_sur_fn = num_sur_fn
        self.num_pert = num_pert
        self.step = step
        self.gamma = gamma


        # optimzation variable
        self.tau = torch.linspace(0, 1, num_cost).cuda()
        self.tau.requires_grad = True

        self.u = None

    @torch.no_grad()
    def _metric_fn_tpr(self, pred, target):
        assert len(pred.shape) == 3 and len(target.shape) == 3, (pred.shape, target.shape)
        assert pred.shape[-1] == target.shape[-1], (pred.shape, target.shape)

        pred_pos = torch.index_select(pred, dim=2, index=target.view(-1).eq(1).nonzero().view(-1))
        tpr = (pred_pos > self.tau.view(-1, 1, 1)).sum(2) / pred_pos.shape[2]
        return tpr

    @torch.no_grad()
    def _metric_fn_fpr(self, pred, target, tau):
        assert len(pred.shape) == 3 and len(target.shape) == 3, (pred.shape, target.shape)
        assert pred.shape[-1] == target.shape[-1], (pred.shape, target.shape)

        pred_neg = torch.index_select(pred, dim=2, index=target.view(-1).ne(1).nonzero().view(-1))
        fpr = (pred_neg.unsqueeze(1) > tau.view(len(pred_neg), -1, 1, 1)).sum(-1) / pred_neg.shape[-1]

        return fpr

    @abstractmethod
    def surrogate_fn(self, pred, target, **kwargs):
        pass

    def solve_jacobian_l_s_inv(self, scores, labels):
        def f(x):
            return self.surrogate_fn(x, labels)

        jacobian_l_s = jacrev(f)(scores)


        with torch.no_grad():
            jacobian_l_s_inv = torch.linalg.pinv(jacobian_l_s)

        return jacobian_l_s_inv.permute(0,2,1)

    def grad_delta_wrt_u(self, pred, target):
        num_pert = self.num_pert
        num_tau = len(self.tau)
        num_sur_fn = self.num_sur_fn
        gaussian_y = torch.randn(num_tau, 30+1, device=pred.device)
        gaussian_z = torch.randn(num_pert+1, num_sur_fn, device=pred.device)
        gaussian_z[0] *= 0
        step_y = 10*self.step

        jacobian_l_s_inv = self.solve_jacobian_l_s_inv(pred, target) # num_tau * num_sur_fn * N

        def psi_given_u(u):
            optimal_scores = torch.bmm(u.view(num_tau, num_pert+1, num_sur_fn), jacobian_l_s_inv) # num_tau * (num_pert+1) * N
            psi_pos_all = self._metric_fn_tpr(optimal_scores, target.view(1, 1, -1)) # num_tau * (num_pert+1)
            
            tau_y = self.tau.view(-1, 1) + step_y * gaussian_y
            psi_neg_all = self._metric_fn_fpr(optimal_scores, target.view(1, 1, -1), tau_y) # num_tau * 31 * (num_pert+1)
            psi_neg_all = ((psi_neg_all[:, 1:] - psi_neg_all[:, :1]) * gaussian_y[:, 1:].unsqueeze(-1)).mean(1) / step_y  # num_tau * (num_pert+1)

            return psi_pos_all, psi_neg_all

        u_pert = self.u.view(num_tau, 1, num_sur_fn) + self.step * gaussian_z.unsqueeze(0)
        psi_pos_all, psi_neg_all = psi_given_u(u_pert)
        psi_pos, psi_pos_z = psi_pos_all[:, :1], psi_pos_all[:, 1:]
        d_pos = ((psi_pos_z - psi_pos).unsqueeze(-1) * gaussian_z[1:].unsqueeze(0)).mean(1) / self.step

        psi_neg, psi_neg_z = psi_neg_all[:, :1], psi_neg_all[:, 1:]
        d_neg = ((psi_neg_z - psi_neg).unsqueeze(-1) * gaussian_z[1:].unsqueeze(0)).mean(1) / self.step

        grad_delta = psi_pos * d_neg + psi_neg * d_pos


        return grad_delta

    def outter_loss(self, pred, target):
        pred = pred.view(-1)
        target = target.view(-1)

        sur_losses = self.surrogate_fn(pred, target) # num_tau * num_sur_fn

        if self.u is None:
            self.u = torch.zeros(len(self.tau), self.num_sur_fn).cuda()
            self.u.requires_grad = False
            self.u.copy_(sur_losses.data)
        self.u = self.gamma * sur_losses.data + (1 - self.gamma) * self.u

        grad_delta_wrt_u = self.grad_delta_wrt_u(pred, target) # num_tau * num_sur_fn

        # print("\n")
        # print(grad_delta_wrt_u.shape, grad_delta_wrt_u.max().item(), grad_delta_wrt_u.min().item(), grad_delta_wrt_u.mean().item())
        # print("\n")

        return grad_delta_wrt_u, sur_losses

    def inner_loss(self, pred, target):
        pred = pred.data.view(-1)
        target = target.view(-1)

        pred_p = pred[target.eq(1)].reshape((-1, 1))
        pred_n = pred[target.ne(1)].reshape((-1, 1))
        pos = torch.mean(self.c * self.pi*torch.mean(1-1/(1+torch.exp(-7*(pred_p-self.tau))),dim=0))
        neg = torch.mean((1-self.c) * (1-self.pi)*torch.mean(1/(1+torch.exp(-7*(pred_n-self.tau))),dim=0))
        return pos + neg

    def param_groups(self):
        return [{'params': self.tau}]


class WAUCFiniteDiffLogisticLoss(_WAUCFiniteDiffBaseLoss):
    def __init__(self, num_cost, pos_prior, cost, num_sur_fn, **kwargs):
        super(WAUCFiniteDiffLogisticLoss, self).__init__(num_cost, pos_prior, cost, num_sur_fn, **kwargs)


    def surrogate_fn(self, pred, target, tau=None, **kwargs):
        assert pred.shape[-1] == target.shape[-1], (pred.shape, target.shape)
        
        if len(pred.shape) == 1:
            pred = pred.unsqueeze(0)
            target = target.unsqueeze(0)
            reduce = True
        else:
            reduce = False

        device = pred.device
        num_batch, num_samples = pred.shape
        if tau is None:
            tau = self.tau
        num_tau = len(tau)

        # batch * tau * gamma * samples        
        pred = pred.view(num_batch, 1, 1, num_samples)
        target = target.view(1, 1, 1, num_samples)

        tau = tau.view(1, num_tau, 1, 1)
        pred_pos = torch.index_select(pred, dim=3, index=target.view(-1).eq(1).nonzero().view(-1)) - tau
        pred_neg = torch.index_select(pred, dim=3, index=target.view(-1).ne(1).nonzero().view(-1)) - tau

        res = []
        beta = 5
        # res.append(square_fn(pred_pos, 1, 5))
        res.append(logistic_fn(pred_pos, 1, 1))
        res.append(exponential_fn(pred_pos, 1, 1))

        # res.append(square_fn(pred_neg, -1, 5))
        res.append(logistic_fn(pred_neg, -1, 1))
        res.append(exponential_fn(pred_neg, -1, 1))

        res.append(gaussin_kernel(pred_pos, 1, 0.03))
        res.append(logistic_kernel(pred_pos, 1, 0.5))

        res.append(gaussin_kernel(pred_neg, 1, 0.03))
        res.append(logistic_kernel(pred_neg, 1, 0.5))

        res = torch.cat([r.mean(-1) for r in res], dim=2)

        if reduce:
            return res[0]
        else:
            return res

def square_fn(x, label, beta=1):
    return torch.square(beta * (1 - label * x))

def logistic_fn(x, label, beta=1):
    return torch.log(1 + torch.exp(beta*-label*x)) / beta

def exponential_fn(x, label, beta=0.7):
    return torch.exp(-beta*label*x - 1)

def gaussin_kernel(x, label, beta=1):
    return torch.exp(-x**2 / (2*beta**2)) * (label+1) / 2

def logistic_kernel(x, label, beta=1):
    return 1 / (2 + torch.exp(x / beta) + torch.exp(-x / beta)) * (label+1) / 2

# def sigmoid_fn(x, label, beta=7.0):
#     return 1 - 1 / (1 + torch.exp(-beta*label*x))

# def sigmoid_d_tau_fn(x, label, beta=7.0):
#     sg = 1 / (1 + torch.exp(beta*label*x))
#     return beta * (1/4 - sg * (1 - sg))

def print_tensor(name, tensor):
    print(name, tensor.max().item(), tensor.min().item(), tensor.mean().item())
