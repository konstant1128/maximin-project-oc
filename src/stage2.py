"""Этап 2 (v2). Диагностика неудачи жёсткого вентиля.

Исправлено против v1:
  - несущий бин определяется автоматически по пространственному спектру;
  - lambda берётся по бину: lambda(xi) = mu + 4*kappa*sin^2(pi*xi/n);
  - зонд вдоль обнаруженной моды, а не вдоль a_0;
  - честный подсчёт переключений, убрана заглушка (источник DeprecationWarning).

Запуск:  python stage2_run.py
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
TAIL = 1000


def descent_run(pr, x0, gammas, etas, hard=False):
    d = GateDescent(pr)
    _, logs = d(x0, gammas, etas, hard=hard)
    X = torch.stack([l['x'] for l in logs])
    phi = np.array([l['phi'] for l in logs])
    top1 = np.array([l['top1'] for l in logs])
    return X, phi, top1


def spatial_spectrum(pr, X, tail=500):
    E = X[-tail:] - pr.x_star
    P = torch.fft.rfft(E, dim=-1).abs() ** 2
    return P.mean(dim=0).numpy()


def mode_eigenvalue(pr, xi):
    """lambda(xi) для H = mu*I + kappa*D^T D (циклическая разность)."""
    return pr.cfg.mu + 4 * pr.cfg.kappa * np.sin(np.pi * xi / pr.cfg.n) ** 2


def probe_vector(pr, xi):
    i = np.arange(pr.cfg.n)
    v = np.cos(2 * np.pi * xi * i / pr.cfg.n)
    v = v / np.linalg.norm(v)
    return torch.tensor(v, dtype=torch.float64)


def analyze_cycle(pr, X, phi, eta, top1):
    P = spatial_spectrum(pr, X)
    xi = int(np.argmax(P))
    lam = float(mode_eigenvalue(pr, xi))
    v = probe_vector(pr, xi)
    s = ((X - pr.x_star) @ v).numpy()
    c = float(pr.Amat[0].norm())

    A_pred = eta * c / abs(2 - eta * lam)
    phi_pred = c * A_pred + 0.5 * lam * A_pred ** 2
    return dict(
        eta=eta, xi=xi, lam=lam,
        доля_моды=float(P[xi] / P.sum()),
        amp_meas=float(np.abs(np.diff(s[-TAIL:])).mean() / 2),
        amp_pred=A_pred,
        dist_meas=float((X[-1] - pr.x_star).norm()),
        dist_pred=A_pred,
        Phi_meas=float(phi[-TAIL:].mean()),
        Phi_pred=phi_pred,
        переключений=int((np.diff(top1) != 0).sum()),
    )

def parseval_mult(n):
    m = torch.full((n // 2 + 1,), 2.0, dtype=torch.float64)
    m[0] = 1.0
    if n % 2 == 0:
        m[-1] = 1.0
    return m


def mode_energies(pr, X, tail=500):
    """Энергии по бинам с нормировкой Парсеваля: сумма = ||x - x*||^2."""
    E = X[-tail:] - pr.x_star
    P = torch.fft.rfft(E, dim=-1).abs() ** 2
    return (P * parseval_mult(pr.cfg.n) / pr.cfg.n).mean(dim=0).numpy()


def analyze_cycle(pr, X, phi, eta, top1, x0):
    carriers = [pr.cfg.n // 2 - q for q in range(1, pr.cfg.M // 2 + 1)]
    En = mode_energies(pr, X)
    xi = int(max(carriers, key=lambda b: En[b]))      # цикл ищем среди несущих
    lam = float(mode_eigenvalue(pr, xi))
    v = probe_vector(pr, xi)
    s = ((X - pr.x_star) @ v).numpy()
    c = float(pr.Amat[0].norm())
    A = eta * c / abs(2 - eta * lam)

    # НЧ-остаток: предсказание линейного затухания по каждой моде
    e0 = (x0 - pr.x_star)
    E0 = (torch.fft.rfft(e0).abs() ** 2 * parseval_mult(pr.cfg.n) / pr.cfg.n).numpy()
    K = X.shape[0]
    lam_all = np.array([mode_eigenvalue(pr, b) for b in range(pr.cfg.n // 2 + 1)])
    decay = (1 - eta * lam_all) ** (2 * K)
    low = np.array([b not in carriers for b in range(pr.cfg.n // 2 + 1)])
    soft_meas = float(np.sqrt(En[low].sum()))
    soft_pred = float(np.sqrt((E0 * decay)[low].sum()))

    return dict(eta=eta, xi=xi, lam=lam,
                доля_цикла=float(En[xi] / En.sum()),
                amp_meas=float(np.abs(np.diff(s[-TAIL:])).mean() / 2), amp_pred=A,
                soft_meas=soft_meas, soft_pred=soft_pred,
                Phi_meas=float(phi[-TAIL:].mean()),
                Phi_pred=c * A + 0.5 * lam * A ** 2,
                переключений=int((np.diff(top1) != 0).sum()))

def main():
    torch.manual_seed(Config.seed)
    pr = TestProblem(Config())
    gt = pr.gamma_target()
    rng = np.random.default_rng(pr.cfg.seed)
    x0 = pr.project(pr.x_star + torch.tensor(0.8 * rng.standard_normal(pr.cfg.n),
                                             dtype=torch.float64))

    base_eta = 1.0 / pr.hess_max()
    runs = {}
    runs['hard argmax'] = descent_run(pr, x0, [1.0] * K, [base_eta] * K, hard=True)
    runs['soft gamma=2'] = descent_run(pr, x0, [2.0] * K, [1.0 / pr.lipschitz(2.0)] * K)
    runs[f'soft gamma={gt:.0f}'] = descent_run(pr, x0, [gt] * K, [1.0 / pr.lipschitz(gt)] * K)

    hard_X, hard_phi, hard_top1 = runs['hard argmax']
    xi_star = int(np.argmax(spatial_spectrum(pr, hard_X)))
    v = probe_vector(pr, xi_star)
    print(f'Несущий бин жёсткого цикла: xi = {xi_star}, '
          f'lambda(xi) = {mode_eigenvalue(pr, xi_star):.6f}')

    # ---------- рис. 1: временной зонд и его FFT ----------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    freqs = np.fft.rfftfreq(K)
    for name, (X, phi, _) in runs.items():
        s = ((X - pr.x_star) @ v).numpy()
        S = torch.fft.rfft(torch.tensor(s)).abs() ** 2
        S = (S / S.max()).numpy()
        ax[0].plot(s[:300], label=name, lw=1.0)
        if name != 'soft gamma=2':      # у soft gamma=2 сигнал на уровне 1e-16
            ax[1].semilogy(freqs, S + 1e-18, label=name, lw=1.0)
    ax[0].axhline(0, color='k', lw=0.5)
    ax[0].set(xlabel='k', ylabel=f'проекция ошибки на моду xi={xi_star}',
              title='Зонд несущей моды: период-2 у hard')
    ax[1].axvline(0.5, color='k', ls='--', lw=0.8)
    ax[1].set(xlabel='частота, циклов/шаг', ylabel='норм. мощность FFT',
              title='Временной спектр: пик на 0.5 = период 2')
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'stage2_temporal.png'), dpi=150)
    plt.close(fig)

    # ---------- рис. 2: пространственный спектр ----------
    fig, ax = plt.subplots(figsize=(8, 4.8))
    xi = np.arange(pr.cfg.n // 2 + 1)
    for name, (X, phi, _) in runs.items():
        ax.semilogy(xi, spatial_spectrum(pr, X) + 1e-32, 'o-', ms=3, lw=1, label=name)
    for q in range(1, pr.cfg.M // 2 + 1):
        ax.axvline(pr.cfg.n // 2 - q, color='grey', ls=':', lw=0.7)
    ax.set(xlabel='пространственная частота xi', ylabel='мощность |FFT(x - x*)|^2',
           title='hard: вся энергия в одной ВЧ-моде; soft gamma=208: ВЧ нет, но ползут НЧ')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'stage2_spatial.png'), dpi=150)
    plt.close(fig)

    # ---------- масштабирование шага ----------
    rows = []
    for f in [1.0, 0.5, 0.25, 0.1, 0.03]:
        eta = base_eta * f
        X, phi, top1 = descent_run(pr, x0, [1.0] * K, [eta] * K, hard=True)
        rows.append(analyze_cycle(pr, X, phi, eta, top1))
    df = pd.DataFrame(rows)
    slope = float(np.polyfit(np.log(df.eta), np.log(df.Phi_meas), 1)[0])

    print('\n=== Масштабирование шага у жёсткого вентиля ===')
    print(df.to_string(index=False, float_format=lambda v: f'{v:.5g}'))
    print(f'\nНаклон log Phi_floor по log eta: {slope:.3f}')
    print('Проверка замкнутой формы на базовом прогоне:')
    r0 = analyze_cycle(pr, hard_X, hard_phi, base_eta, hard_top1)
    print(f'  dist: измерено {r0["dist_meas"]:.10f}, прогноз A = {r0["dist_pred"]:.10f}')
    print(f'  Phi:  измерено {r0["Phi_meas"]:.10f}, прогноз c*A + lam*A^2/2 = {r0["Phi_pred"]:.10f}')

    # ---------- оценка трудоёмкости ----------
    eps = 1e-3
    c = float(pr.Amat[0].norm())
    lam = float(mode_eigenvalue(pr, xi_star))
    A_need = eps / c
    eta_need = 2 * A_need / (c + lam * A_need)
    K_need = np.log(1 / eps) / (eta_need * pr.cfg.mu)
    print(f'\nЧтобы пол Phi <= {eps:g}: нужен eta <= {eta_need:.3e}, '
          f'и тогда K >~ {K_need:.3g} шагов')
    print(f'Для сравнения: soft gamma=2 достиг Phi < 1e-3 за 326 шагов '
          f'(выигрыш ~{K_need / 326:.0f}x)')

    os.makedirs(TAB, exist_ok=True)
    df.to_csv(os.path.join(TAB, 'stage2_eta_scaling.csv'), index=False)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    ax[0].loglog(df.eta, df.Phi_meas, 'o-', label='измеренный пол Phi')
    ax[0].loglog(df.eta, df.Phi_pred, 'k--', lw=1, label='c*A + lam*A^2/2 (по своему бину)')
    ax[0].loglog(df.eta, df.eta * c ** 2 / 2, ':', lw=1, label='асимптота eta*c^2/2')
    ax[0].set(xlabel='eta', ylabel='пол Phi', title='Пол осцилляций ~ eta')
    ax[1].loglog(df.eta, df.amp_meas, 'o', label='амплитуда измерена')
    ax[1].loglog(df.eta, df.amp_pred, 'k--', lw=1, label='A = eta*c/|2 - eta*lambda(xi)|')
    ax[1].set(xlabel='eta', ylabel='амплитуда цикла', title='Теория периода-2 против измерений')
    for a in ax:
        a.grid(alpha=0.3, which='both')
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'stage2_eta_scaling.png'), dpi=150)
    plt.close(fig)
    print(f'\nГрафики сохранены в {FIG}')


if __name__ == '__main__':
    main()