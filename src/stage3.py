import os
import time

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from test_problem import Config, TestProblem
from softmax_gate import SoftmaxGate
from adaptive_kernel import CirculantKernel, oracle_w, parseval_mult, circulant_from_w

FIG = os.path.join('..', 'results', 'figures')
TAB = os.path.join('..', 'results')
K = 2000


def lam_vec(pr):
    n = pr.cfg.n
    b = torch.arange(n // 2 + 1, dtype=torch.float64)
    return pr.cfg.mu + 4 * pr.cfg.kappa * torch.sin(torch.pi * b / n) ** 2


def kernel_descent(pr, x0, gammas, etas, kernel=None, hard=False, use_oracle=False):
    gate = SoftmaxGate(pr)
    x = x0.clone()
    phis, dists = [], []
    for k in range(len(gammas)):
        value, p, grad, F = gate(x, gammas[k], hard=hard)
        if use_oracle:
            w = oracle_w(pr, p.detach(), float(gammas[k]))
            d = torch.fft.irfft(w * torch.fft.rfft(grad), n=pr.cfg.n)
        elif kernel is not None:
            d = kernel(grad)
        else:
            d = grad
        x = pr.project(x - etas[k] * d)
        phis.append(float(pr.phi_hard(x)))
        dists.append(float((x - pr.x_star).norm()))
    return np.array(phis), np.array(dists)


def tests(pr):
    print('=== Проверки ядра ===')
    n = pr.cfg.n
    lam = lam_vec(pr)
    rng = np.random.default_rng(0)
    rows = []

    for mode in ['static', 'adaptive']:
        ker = CirculantKernel(n, lam=lam, mode=mode)
        g = torch.tensor(rng.standard_normal((64, n)), dtype=torch.float64)
        h = torch.tensor(rng.standard_normal(n), dtype=torch.float64)

        with torch.no_grad():
            d = ker(g)
            w = ker.w_hat(g)
            w = w[0] if w.dim() > 1 else w          # спектр, замороженный на g[0]
            A = circulant_from_w(w, n)
            gg, g1, g2 = g[0], g[1], g[2]
            d0 = ker(gg)
            lin = float((ker(g1 + g2) - ker(g1) - ker(g2)).norm())
            lo, hi = ker.bounds(g)

        ip = (d * g).sum(-1)
        rows.append((f'{mode}: min <d,g> по 64 векторам', float(ip.min()), '> 0'))
        rows.append((f'{mode}: запас до нижней границы Парсеваля', float((ip - lo).min()), '>= 0'))
        rows.append((f'{mode}: запас до верхней границы Парсеваля', float((hi - ip).min()), '>= 0'))
        rows.append((f'{mode}: симметрия при замороженном w', float((d0 @ h) - (gg @ (A @ h))), '~ 0'))
        rows.append((f'{mode}: d == A g при замороженном w', float((d0 - A @ gg).norm()), '~ 0'))
        rows.append((f'{mode}: A циркулянтна', float((A - torch.roll(torch.roll(A, 1, 0), 1, 1)).norm()), '~ 0'))
        rows.append((f'{mode}: нелинейность ||C(g1+g2)-Cg1-Cg2||', lin,
                     '0 у static, > 0 у adaptive'))

    df = pd.DataFrame(rows, columns=['проверка', 'значение', 'ожидание'])
    print(df.to_string(index=False, float_format=lambda v: f'{v:.3e}'))

    # ---------- сложность ----------
    print('\n=== Сложность: БПФ против наивной матрицы ===')
    rows = []
    for nn_ in [256, 512, 1024, 2048, 4096, 8192, 16384]:
        ker = CirculantKernel(nn_, mode='static')
        g = torch.randn(nn_, dtype=torch.float64)
        with torch.no_grad():
            w0 = ker.w_hat(g)
        C = circulant_from_w(w0.detach(), nn_)
        for _ in range(5):
            ker(g)
            if nn_ <= 4096:
                C @ g
        rep = 200 if nn_ <= 2048 else 30
        t0 = time.perf_counter()
        for _ in range(rep):
            ker(g)
        t_fft = (time.perf_counter() - t0) / rep
        if nn_ <= 4096:
            t0 = time.perf_counter()
            for _ in range(rep):
                C @ g
            t_mat = (time.perf_counter() - t0) / rep
        else:
            t_mat = float('nan')
        rows.append(dict(n=nn_, t_fft=t_fft, t_matmul=t_mat, отношение=t_mat / t_fft))
    dt = pd.DataFrame(rows)
    print(dt.to_string(index=False, float_format=lambda v: f'{v:.3e}'))
    os.makedirs(TAB, exist_ok=True)
    dt.to_csv(os.path.join(TAB, 'stage3_complexity.csv'), index=False)

    # ---------- графики ----------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ok = dt.t_matmul.notna()
    n_last_fft = float(dt.n.iloc[-1]); t_last_fft = float(dt.t_fft.iloc[-1])
    ref_fft = t_last_fft * (dt.n * np.log2(dt.n)) / (n_last_fft * np.log2(n_last_fft))
    ax[0].loglog(dt.n, dt.t_fft, 'o-', label='БПФ-ядро')
    ax[0].loglog(dt.n, ref_fft, 'k--', lw=1, label='наклон n log n')
    if ok.any():
        n_last_m = float(dt.n[ok].iloc[-1]); t_last_m = float(dt.t_matmul[ok].iloc[-1])
        ref_mat = t_last_m * (dt.n / n_last_m) ** 2
        ax[0].loglog(dt.n[ok], dt.t_matmul[ok], 's-', label='плотная матрица')
        ax[0].loglog(dt.n[ok], ref_mat[ok], 'k:', lw=1, label='наклон n^2')
    ax[0].set(xlabel='n', ylabel='время применения, с',
              title='Стоимость применения ядра: пересечение ~ n=1024')
    ax[0].grid(alpha=0.3, which='both')
    ax[0].legend(fontsize=8)

    ker = CirculantKernel(pr.cfg.n, lam=lam_vec(pr), mode='static')
    g0 = torch.randn(pr.cfg.n, dtype=torch.float64)
    with torch.no_grad():
        A = circulant_from_w(ker.w_hat(g0), pr.cfg.n).numpy()
    im = ax[1].imshow(A, cmap='RdBu_r')
    ax[1].set(title='Матрица внимания A_ij = w_{(i-j) mod n}', xlabel='ключ j', ylabel='запрос i')
    fig.colorbar(im, ax=ax[1])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'stage3_kernel.png'), dpi=150)
    plt.close(fig)
    return dt


def compare(pr):
    print('\n=== Сравнение спусков, gamma = 208 и hard ===')
    gt = pr.gamma_target()
    lam = lam_vec(pr)
    rng = np.random.default_rng(pr.cfg.seed)
    x0 = pr.project(pr.x_star + torch.tensor(0.8 * rng.standard_normal(pr.cfg.n),
                                             dtype=torch.float64))
    grid = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    rows, curves = [], {}
    for hard in [False, True]:
        tag = 'hard' if hard else f'soft gamma={gt:.0f}'
        for name in ['plain', 'static 1/lambda', 'adaptive', 'oracle']:
            best = None
            for eta in grid:
                ker = None
                if name == 'static 1/lambda':
                    ker = CirculantKernel(pr.cfg.n, lam=lam, mode='static')
                elif name == 'adaptive':
                    ker = CirculantKernel(pr.cfg.n, lam=lam, mode='adaptive')
                phis, dists = kernel_descent(pr, x0, [gt] * K, [eta] * K,
                                             kernel=ker, hard=hard,
                                             use_oracle=(name == 'oracle'))
                if best is None or phis[-1] < best[0]:
                    best = (phis[-1], eta, phis, dists)
            phi_end, eta, phis, dists = best
            rows.append(dict(режим=tag, метод=name, лучший_eta=eta,
                             Phi_final=phi_end, dist_final=dists[-1]))
            curves[(tag, name)] = phis
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f'{v:.5g}'))
    df.to_csv(os.path.join(TAB, 'stage3_compare.csv'), index=False)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for j, tag in enumerate([f'soft gamma={gt:.0f}', 'hard']):
        for (t, name), ph in curves.items():
            if t == tag:
                ax[j].semilogy(np.arange(K), ph.clip(min=1e-16), lw=1, label=name)
        ax[j].set(xlabel='k', ylabel='Phi(x_k)', title=tag)
        ax[j].grid(alpha=0.3)
        ax[j].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'stage3_compare.png'), dpi=150)
    plt.close(fig)
    return df


def main():
    torch.manual_seed(Config.seed)
    pr = TestProblem(Config())
    tests(pr)
    compare(pr)
    print(f'\nГрафики в {FIG}, таблицы в {TAB}')


if __name__ == '__main__':
    main()