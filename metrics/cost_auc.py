import numpy as np


class CostAUCMetric(object):
    def __init__(self, num_cost, pos_prior, cost, beta=7.0, h=0.2):
        self.beta = beta
        self.h = h
        self.pi = pos_prior
        self.c = np.sort(cost, axis=1)[:, ::-1]
        self.K = num_cost

        # optimzation variable
        # self.tau = np.zeros((1, self.K)) + 0.5
        self.constant = np.sqrt(2*np.pi)

    def _tpr_fn(self, pred, target, tau):
        pred_p = pred[target == 1].reshape((-1, 1))
        return np.mean(pred_p >= tau, axis=0)

    def _delta_fpr_fn(self, pred, target, tau):
        pred_n = pred[target != 1].reshape((-1, 1))
        fpr = np.mean(pred_n >= tau, axis=0)
        # print("fpr", fpr)
        # print(tau)

        # return fpr[:-1] - fpr[1:]

        tau = tau.reshape(-1)
        n_tau = len(tau) - 1
        ks = int(0.1 * n_tau)
        # ks = 1
        fpr_ = np.concatenate((fpr[:ks], fpr, fpr[-ks:]), axis=0)
        tau_ = np.concatenate((tau[:ks], tau, tau[-ks:]), axis=0)

        sort_idx = np.argsort(tau_)
        fpr_ = fpr_[sort_idx]
        tau_ = tau_[sort_idx]

        fpr_d = []
        for k in range(ks + 1):
            fpr_d.append((fpr_[k+ks:k+ks+n_tau] - fpr_[k:k+n_tau]) / (0.01 + tau_[k+ks:k+ks+n_tau] - tau_[k:k+n_tau]))

        fpr_d = np.array(fpr_d).mean(0)

        return fpr_d

        # return (fpr[:-1] - fpr[1:]) / (tau.reshape(-1)[:-1] - tau.reshape(-1)[1:] + 1e-6)
        # delta_fpr_left = (fpr[:-2] - fpr[1:-1])
        # delta_fpr_right = (fpr[1:-1] - fpr[2:])
        # return 0.5 * (delta_fpr_left + delta_fpr_right)

    def wauc(self, pred, target):
        # tau = np.concatenate([np.array([[0]]), self.tau, np.array([[1]])], axis=1)
        tau = self.tau
        delta_fpr = self._delta_fpr_fn(pred, target, tau)
        tpr = self._tpr_fn(pred, target, (tau[:, :-1]+tau[:, 1:])/2)
        # tpr = self._tpr_fn(pred, target, tau)
        # tpr = (tpr[:-1] + tpr[1:]) / 2

        # print(tpr.max(), tpr.min(), delta_fpr.max(), delta_fpr.min())

        # print("tau", tau.reshape(-1))
        # print("tpr", tpr.reshape(-1))
        # print("delta_fpr", delta_fpr.reshape(-1))

        # print('='*20)
        # print(tpr)
        # print(delta_fpr)

        return np.sum(tpr * delta_fpr) / np.sum(delta_fpr)

    def wauc_hat(self, pred, target):
        pred_p = pred[target==1].reshape((-1, 1))
        pred_n = pred[target!=1].reshape((-1, 1))

        fpr_pdf = np.mean(np.exp(-np.square((pred_n-self.tau)/self.h))/self.constant, axis=0)/self.h
        TPR = np.mean((pred_p-self.tau)>=0, axis=0)
        res = np.mean(fpr_pdf*TPR)

        return res

    def cost(self, pred, target):
        pred_p = pred[target==1].reshape((-1, 1))
        pred_n = pred[target!=1].reshape((-1, 1))

        pos = np.mean(self.c * np.mean((self.tau-pred_p)>=0,axis=0))
        neg = np.mean((1-self.c) * np.mean((pred_n-self.tau)>=0,axis=0))
        return pos + neg

    def profit(self, pred, weight, resp, date):
        weight = weight / weight.sum() * 3.03 * 2390491 / 2
        tau = self.tau.mean()
        count_i = len(np.unique(date))
        pred = (pred > tau).astype(np.int32)
        Pi = np.bincount(date, weight * resp * pred)
        t = np.sum(Pi) / np.sqrt(np.sum(Pi ** 2)) * np.sqrt(250 / count_i)
        u = np.clip(t, 0, 6) * np.sum(Pi)

        return u

    def solve_tau(self, pred, target):
        # print('\n', pred.max().item(), pred.min().item(), pred.mean().item(), pred.std().item())
        # print(target.max().item(), target.min().item(), target.mean().item(), target.std().item(), '\n')
        # if len(pred) > 10000:
        #     pred = pred[:10000]
        #     target = target[:10000]

        pred_p = pred[target==1].reshape(-1).reshape((-1, 1))
        pred_n = pred[target!=1].reshape(-1).reshape((-1, 1))

        # print("pred_p", pred_p.reshape(-1))
        # print("pred_n", pred_n.reshape(-1))
        # print("cost", self.c[0])

        tau = np.linspace(pred.min(), pred.max(), 1000).reshape((1, -1))
        tpr = np.mean(pred_p >= tau, axis=0)
        fpr = np.mean(pred_n >= tau, axis=0)

        self.tau = np.zeros((1, self.K)) + 0.5
        for k in range(self.K):
            pos = self.c[0, k] * (1 - tpr)
            neg = (1-self.c[0, k]) * fpr
            op_k = np.argmin(pos + neg)
            self.tau[0, k] = tau[0, op_k]

        # print("tau", self.tau[0])

        # print('\n tau:', self.tau.mean(), '\n')
