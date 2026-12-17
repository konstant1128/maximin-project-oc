"""Этап 4. Обучение оптимизатора: развёртка K шагов как глубокая сеть.

Учим параметры расписаний gamma_k = min(gmax, b q^k), eta_k = eta0/sqrt(1+delta k)
через градиент по развёртке (create_graph=True), потеря = средний Phi(x_K).
Сравнение: ручное / обученное на K=50 / обученное на K=500, без ядра и с ядром,
на свежей выборке стартов и на K_test = 2000.

"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from test_problem import Config, TestProblem
from adaptive_kernel import CirculantKernel

FIG = os.path.join('..', 'results', 'figures')
TAB = os.path.join('..', 'results')
K_TEST = 2000


def lam_vec(pr):
    b = torch.arange(pr.cfg.n // 2 + 1, dtype=torch.float64)
    return pr.cfg.mu + 4 * pr.cfg.kappa * torch.sin(torch.pi * b / pr.cfg.n) ** 2


class Schedule(nn.Module):
    def __init__(self, gmax, b=1.0, q=1.02, eta0=0.05, delta=1e-3):
        super().__init__()
        self.lb = nn.Parameter(torch.log(torch.tensor(float(b))))
        self.lq = nn.Parameter(torch.log(torch.tensor(float(q))))
        self.le0 = nn.Parameter(torch.log(torch.tensor(float(eta0))))
        self.ld = nn.Parameter(torch.log(torch.tensor(float(delta))))
        self.gmax = float(gmax)

    def arrays(self, K):
        k = torch.arange(K, dtype=torch.float64)
        gamma = torch.exp(torch.clamp(self.lb + k * self.lq, max=np.log(self.gmax)))
        eta = torch.exp(self.le0) / torch.sqrt(1.0 + torch.exp(self.ld) * k)
        return gamma, eta

    def describe(self):
        return dict(b=float(torch.exp(self.lb)), q=float(torch.exp(self.lq)),
                    eta0=float(torch.exp(self.le0)), delta=float(torch.exp(self.ld)))


def unroll(pr, x0, gamma, eta, kernel=None, analytic=False):
    """K шагов = K слоёв. analytic=False: градиент через autograd с create_graph=True."""
    x = x0.clone()
    if not analytic:
        x = x.requires_grad_(True)
    for k in range(gamma.shape[0]):
        if analytic:
            g = pr.grad_phi_gamma(x, gamma[k])
        else:
            phi = pr.phi_gamma(x, gamma[k])
            g = torch.autograd.grad(phi.sum(), x, create_graph=True)[0]
        if kernel is not None:
            g = kernel(g)
        x = pr.project(x - eta[k] * g)
    return x


def make_starts(pr, B, seed):
    rng = np.random.default_rng(seed)
    return pr.project(pr.x_star + torch.tensor(0.8 * rng.standard_normal((B, pr.cfg.n)),
                                               dtype=torch.float64))


def train_schedule(pr, K, kernel, epochs, B, lr=3e-2, seed=1):
    sched = Schedule(pr.gamma_target())
    opt = torch.optim.Adam(sched.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    hist = []
    for ep in range(epochs):
        x0 = make_starts(pr, B, int(rng.integers(1 << 30)))
        gamma, eta = sched.arrays(K)
        x = unroll(pr, x0, gamma, eta, kernel, analytic=False)
        loss = pr.phi_hard(x).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(loss))
        if (ep + 1) % 25 == 0:
            print(f'    ep {ep+1:4d}/{epochs}: loss={loss.item():.6g}  {sched.describe()}')
    return sched, hist


def manual_arrays(pr, K):
    g = np.minimum(pr.gamma_target(), 1.02 ** np.arange(K))
    e = 1.0 / np.array([pr.lipschitz(gk) for gk in g])
    return (torch.tensor(g, dtype=torch.float64), torch.tensor(e, dtype=torch.float64))


def eval_curve(pr, gamma, eta, kernel, seeds=(10, 11, 12), B=64):
    """Средний Phi по свежим стартам, кривая по k до K_TEST."""
    K = gamma.shape[0]
    curves = []
    with torch.no_grad():
        for s in seeds:
            x = make_starts(pr, B, s)
            rec = []
            for k in range(K):
                g = pr.grad_phi_gamma(x, gamma[k])
                if kernel is not None:
                    g = kernel(g)
                x = pr.project(x - eta[k] * g)
                rec.append(float(pr.phi_hard(x).mean()))
            curves.append(rec)
    C = np.array(curves)
    return C.mean(axis=0), C.std(axis=0)


def main():
    torch.manual_seed(Config.seed)
    pr = TestProblem(Config())
    lam = lam_vec(pr)
    kernel = CirculantKernel(pr.cfg.n, lam=lam, mode='static')

    configs = {}
    gm, em = manual_arrays(pr, K_TEST)
    configs['manual, без ядра'] = (gm, em, None)
    ek = torch.full((K_TEST,), 0.003, dtype=torch.float64)   # лучший eta из сетки этапа 3
    configs['manual+kernel (eta из сетки)'] = (gm, ek, kernel)

    print('=== Обучение расписаний ===')
    for tag, K, kern, epochs, B in [
        ('learned K=50, без ядра', 50, None, 150, 32),
        ('learned K=500, без ядра', 500, None, 60, 16),
        ('learned K=50 + kernel', 50, kernel, 150, 32),
        ('learned K=500 + kernel', 500, kernel, 60, 16),
    ]:
        print(f'  {tag}:')
        sched, hist = train_schedule(pr, K, kern, epochs, B)
        with torch.no_grad():
            g, e = sched.arrays(K_TEST)
        configs[tag] = (g.clone(), e.clone(), kern)
        np.savez(os.path.join(TAB, f'stage4_sched_{K}_{("kernel" if kern else "plain")}.npz'),
                 gamma=g.numpy(), eta=e.numpy(), hist=np.array(hist),
                 **{k: np.array(v) for k, v in sched.describe().items()})

    print('\n=== Оценка на свежих стартах, K_TEST = 2000 ===')
    rows, curves = [], {}
    for name, (g, e, kern) in configs.items():
        mean, std = eval_curve(pr, g, e, kern)
        curves[name] = mean
        rows.append(dict(метод=name,
                         Phi_at_50=mean[49],
                         Phi_at_500=mean[499],
                         Phi_at_2000=mean[-1],
                         std_at_2000=std[-1]))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f'{v:.5g}'))
    df.to_csv(os.path.join(TAB, 'stage4_compare.csv'), index=False)

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
    for name, (g, e, kern) in configs.items():
        if name.startswith('learned'):
            ax[0].semilogy(g[:400].numpy(), lw=1, label=name)
            ax[1].semilogy(e[:400].numpy(), lw=1, label=name)
    gmm, emm = manual_arrays(pr, 400)
    ax[0].semilogy(gmm.numpy(), 'k--', lw=1, label='manual')
    ax[1].semilogy(emm.numpy(), 'k--', lw=1, label='manual')
    ax[0].set(xlabel='k', ylabel='gamma_k', title='Обученные расписания gamma')
    ax[1].set(xlabel='k', ylabel='eta_k', title='Обученные расписания eta')
    for a in ax[:2]:
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    for name, c in curves.items():
        ax[2].semilogy(np.arange(K_TEST), c.clip(min=1e-16), lw=1, label=name)
    ax[2].set(xlabel='k', ylabel='средний Phi по свежим стартам',
              title='Обобщение на K_TEST = 2000')
    ax[2].grid(alpha=0.3)
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'stage4_compare.png'), dpi=150)
    plt.close(fig)
    print(f'\nГрафики в {FIG}, таблицы и расписания в {TAB}')


if __name__ == '__main__':
    main()