"""Этап 1. Проверки эталона, сравнение мягкого и жёсткого вентиля, графики.

Запуск:  python stage1_run.py
Блокнот: verify() / run_experiments() / make_figures() — по ячейкам.
"""
import os

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from test_problem import Config, TestProblem
from softmax_gate import GateDescent

FIG = os.path.join('..', 'results', 'figures')
TAB = os.path.join('..', 'results')
K = 4000


def _eta(pr, gamma, hard=False):
    L = pr.hess_max() if hard else pr.lipschitz(gamma)
    return 1.0 / L

def viol(gap):
    """Неравенство вида gap >= 0: нарушено только если gap < 0."""
    return float(min(0.0, gap))


def verify(pr):
    print('=== Проверка эталонных свойств ===')
    cfg = pr.cfg
    xs = pr.x_star
    F_star = pr.F(xs)
    rows = []

    rows.append(('F_m(x*) = 0 для всех m', float(F_star.abs().max()), 1e-12))
    rows.append(('Phi(x*) = 0', float(pr.phi_hard(xs)), 1e-12))
    rows.append(('sum_m a_m = 0', float(pr.Amat.sum(0).abs().max()), 1e-12))

    for gamma in [1.0, 10.0, pr.gamma_target()]:
        rows.append((f'Phi_gamma(x*) = ln M/gamma, gamma={gamma:.1f}',
                     float(pr.phi_gamma(xs, gamma) - np.log(cfg.M) / gamma), 1e-12))
        rows.append((f'||grad Phi_gamma(x*)|| = 0, gamma={gamma:.1f}',
                     float(pr.grad_phi_gamma(xs, gamma).norm()), 1e-12))

    rng = np.random.default_rng(cfg.seed)
    X = torch.tensor(rng.uniform(cfg.lo, cfg.hi, size=(200, cfg.n)), dtype=torch.float64)
    Fv = pr.F(X)
    sandwich = torch.maximum((pr.phi_gamma(X, 5.0) - Fv.max(-1).values).min(),
                             torch.tensor(0.0))
    upper = (Fv.max(-1).values + np.log(cfg.M) / 5.0 - pr.phi_gamma(X, 5.0)).min()
    rows.append(('max F <= Phi_gamma', viol((pr.phi_gamma(X, 5.0) - Fv.max(-1).values).min()), 1e-12))
    rows.append(('Phi_gamma <= max F + ln M/gamma',
             viol((Fv.max(-1).values + np.log(cfg.M) / 5.0 - pr.phi_gamma(X, 5.0)).min()), 1e-12))
    rows.append(('Phi >= f0(x - x*)', viol((pr.phi_hard(X) - pr.certificate(X)).min()), 1e-12))

    x = torch.tensor(rng.uniform(cfg.lo, cfg.hi, size=cfg.n), dtype=torch.float64)
    g_an = pr.grad_phi_gamma(x, 7.0)
    xg = x.clone().requires_grad_(True)
    g_auto = torch.autograd.grad(pr.phi_gamma(xg, 7.0), xg)[0]
    rows.append(('grad аналитический == autograd', float((g_an - g_auto).norm()), 1e-10))

    # grad^2 Phi_gamma = H + gamma * Cov_p(a)
    gamma = 7.0
    D = pr.D_matrix()
    H = cfg.mu * torch.eye(cfg.n, dtype=torch.float64) + cfg.kappa * (D.T @ D)
    p = pr.weights(x, gamma)
    Abar = p @ pr.Amat
    Ac = pr.Amat - Abar
    Cov = (Ac * p.unsqueeze(-1)).T @ Ac
    Hess_theory = H + gamma * Cov
    Hess_auto = torch.autograd.functional.hessian(lambda z: pr.phi_gamma(z, gamma), x)
    rows.append(('grad^2 Phi_gamma = H + gamma*Cov_p(a)',
                 float((Hess_theory - Hess_auto).norm()), 1e-9))

    df = pd.DataFrame(rows, columns=['проверка', 'невязка', 'допуск'])
    df['ok'] = df['невязка'].abs() <= df['допуск']
    print(df.to_string(index=False, float_format=lambda v: f'{v:.3e}'))
    print(f'gamma_target = ln M / eps = {pr.gamma_target():.2f}')
    print(f'lambda_max(H) = {pr.hess_max():.3f}, '
          f'lambda_max(Cov(a)) = {pr.lam_cov:.3f}')
    return df


def run_experiments(pr):
    print('\n=== Основные прогоны (полное пространство) ===')
    cfg = pr.cfg
    gt = pr.gamma_target()
    rng = np.random.default_rng(cfg.seed)
    x0 = pr.project(pr.x_star + torch.tensor(0.8 * rng.standard_normal(cfg.n),
                                             dtype=torch.float64))
    descent = GateDescent(pr)

    runs = {}
    specs = [
        ('hard argmax', dict(hard=True, gammas=[1.0] * K)),
        ('soft gamma=2', dict(hard=False, gammas=[2.0] * K)),
        (f'soft gamma={gt:.0f}', dict(hard=False, gammas=[gt] * K)),
        ('soft schedule', dict(hard=False,
                               gammas=[min(gt, 1.0 * 1.02 ** k) for k in range(K)])),
    ]
    for name, sp in specs:
        gammas = sp['gammas']
        etas = [_eta(pr, g, sp['hard']) for g in gammas]
        xf, logs = descent(x0, gammas, etas, hard=sp['hard'])
        runs[name] = dict(logs=logs, gammas=gammas, etas=etas, hard=sp['hard'])

    rows = []
    for name, r in runs.items():
        lg = r['logs']
        phi = np.array([d['phi'] for d in lg])
        top1 = np.array([d['top1'] for d in lg])
        hit = np.flatnonzero(phi < 1e-3)
        rows.append(dict(
            метод=name,
            eta_start=r['etas'][0],
            eta_end=r['etas'][-1],
            Phi_final=phi[-1],
            dist_final=lg[-1]['dist'],
            переключений=int((np.diff(top1) != 0).sum()),
            entropy_mean=float(np.mean([d['entropy'] for d in lg])),
            шаг_до_Phi_1e3=int(hit[0]) if hit.size else -1,
        ))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    os.makedirs(TAB, exist_ok=True)
    df.to_csv(os.path.join(TAB, 'stage1_metrics.csv'), index=False)
    return runs, x0, df


def plane_runs(pr, c0=(1.2, -1.0)):
    """Честная 2D-задача: спуск ограничен плоскостью двух координат."""
    gt = pr.gamma_target()
    descent = GateDescent(pr, plane_idx=(0, 1))
    x0 = descent.from_plane(torch.tensor(c0, dtype=torch.float64))
    Kp = 800
    out = {}
    for name, hard, gammas in [
        ('hard argmax', True, [1.0] * Kp),
        ('soft gamma=2', False, [2.0] * Kp),
        (f'soft gamma={gt:.0f}', False, [gt] * Kp),
    ]:
        etas = [_eta(pr, g, hard) for g in gammas]
        _, logs = descent(x0, gammas, etas, hard=hard)
        out[name] = np.array([d['c'].numpy() for d in logs])
    return out


def make_figures(pr, runs, x0, paths):
    os.makedirs(FIG, exist_ok=True)
    gt = pr.gamma_target()

    # --- рис. 1: сходимость ---
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, r in runs.items():
        phi = np.array([d['phi'] for d in r['logs']])
        dist = np.array([d['dist'] for d in r['logs']])
        ax[0].semilogy(phi.clip(min=1e-16), label=name)
        ax[1].semilogy(dist.clip(min=1e-16), label=name)
    ax[0].set(xlabel='k', ylabel='Phi(x_k)', title='Значение точной задачи')
    ax[1].set(xlabel='k', ylabel='||x_k - x*||', title='Расстояние до эталона')
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'stage1_convergence.png'), dpi=150)
    plt.close(fig)

    # --- рис. 2: плоскость двух координат ---
    grid = np.linspace(-1.5, 1.5, 161)
    C1, C2 = np.meshgrid(grid, grid, indexing='ij')
    C = torch.tensor(np.stack([C1.ravel(), C2.ravel()], axis=1), dtype=torch.float64)
    X = pr.x_star + C @ GateDescent(pr, plane_idx=(0, 1)).B.T
    Fv = pr.F(X)
    Phi = Fv.max(-1).values.numpy().reshape(C1.shape)
    srt = torch.sort(Fv, dim=-1, descending=True).values
    gap = (srt[:, 0] - srt[:, 1]).numpy().reshape(C1.shape)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    cf = ax.contourf(C1, C2, Phi, levels=40, cmap='viridis', alpha=0.85)
    ax.contour(C1, C2, gap, levels=[0.05], colors='w', linewidths=1.5, linestyles='--')
    styles = {'hard argmax': ('red', '-'), 'soft gamma=2': ('orange', '-'),
              f'soft gamma={gt:.0f}': ('cyan', '-')}
    for name, P in paths.items():
        col, ls = styles[name]
        ax.plot(P[:, 0], P[:, 1], ls, color=col, lw=1.2, label=name)
        ax.plot(P[0, 0], P[0, 1], 'o', color=col, ms=5)
    ax.plot(0, 0, 'w*', ms=14, label='x* (оптимум)')
    ax.set(xlabel=f'координата {0}: c_0', ylabel=f'координата {1}: c_1',
           title='Phi на плоскости двух координат; белым пунктиром — ребро переключения')
    fig.colorbar(cf, ax=ax, label='Phi')
    ax.legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'stage1_plane.png'), dpi=150)
    plt.close(fig)

    # --- рис. 3: ширина окна переключения ---
    a0 = pr.Amat[0]
    u = a0 / a0.norm()
    ts = np.linspace(-0.15, 0.15, 1201)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for gamma in [1.0, 5.0, 20.0, gt]:
        ratio, gnorm = [], []
        for t in ts:
            x = pr.x_star + float(t) * u
            p = pr.weights(x, gamma)
            ratio.append(float(p[0] / (p[0] + p[1])))
            gnorm.append(float(pr.grad_phi_gamma(x, gamma).norm()))
        ax[0].plot(ts, ratio, label=f'gamma={gamma:.0f}')
        ax[1].plot(ts, gnorm, label=f'gamma={gamma:.0f}')
    delta = 2 * ts * float(a0.norm())          # F_0 - F_1 вдоль направления u
    ax[0].plot(ts, 1 / (1 + np.exp(-1.0 * delta)), 'k--', lw=1, label='hard (argmax)')
    gn_hard = [float(pr.grad_hard(pr.x_star + float(t) * u).norm()) for t in ts]
    ax[1].plot(ts, gn_hard, 'k--', lw=1, label='hard (argmax)')
    ax[0].set(xlabel='t вдоль (a_0 - a_1)', ylabel='p_0 / (p_0 + p_1)',
              title='Окно переключения шириной ~1/gamma')
    ax[1].set(xlabel='t вдоль (a_0 - a_1)', ylabel='||grad||',
              title='Разрыв градиента у жёсткого вентиля')
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'stage1_switch_window.png'), dpi=150)
    plt.close(fig)

    # --- рис. 4: расписание и активность ветвей ---
    r = runs['soft schedule']
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].semilogy(r['gammas'], label='gamma_k')
    ax[0].axhline(gt, color='k', ls='--', lw=1, label='ln M / eps')
    ax[0].set(xlabel='k', ylabel='gamma_k', title='Расписание обратной температуры')
    ax0b = ax[0].twinx()
    ax0b.plot(r['etas'], color='tab:red', lw=1, label='eta_k')
    ax0b.set_ylabel('eta_k', color='tab:red')
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc='center left')

    for name in ['hard argmax', 'soft schedule']:
        top1 = [d['top1'] for d in runs[name]['logs'][:600]]
        ax[1].plot(top1, lw=0.8, label=name)
    ax[1].set(xlabel='k', ylabel='argmax ветвь', title='Переключения у ребра')
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'stage1_schedule.png'), dpi=150)
    plt.close(fig)
    print(f'\nГрафики сохранены в {FIG}')


def main():
    torch.manual_seed(Config.seed)
    pr = TestProblem(Config())
    verify(pr)
    runs, x0, df = run_experiments(pr)
    paths = plane_runs(pr)
    make_figures(pr, runs, x0, paths)


if __name__ == '__main__':
    main()