"""Этап 1. Тестовая задача минимакса с точным эталоном.

Phi(x)   = max_m F_m(x)
F_m(x)   = f0(x - x*) + <a_m, x - x*>
f0(y)    = mu/2 ||y||^2 + kappa/2 ||D y||^2,  D — циклическая первая разность
sum_m a_m = 0,  x* — гладкий периодический профиль, a_m — знакопеременный зигзаг

Свойства:
  1) F_m(x*) = 0 для всех m  =>  Phi(x*) = 0, активны все M ветвей;
  2) Phi(x) >= f0(x - x*) >= mu/2 ||x - x*||^2;
  3) x* — глобальный минимум Phi_gamma при любом gamma > 0,
     Phi_gamma(x*) = ln M / gamma,  grad Phi_gamma(x*) = 0;
  4) grad^2 Phi_gamma = H + gamma * Cov_p(a),  H = mu I + kappa D^T D.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class Config:
    n: int = 32
    M: int = 8            # чётное: попарная конструкция a_m
    mu: float = 0.05
    kappa: float = 1.0
    A: float = 1.0
    lo: float = -2.0
    hi: float = 2.0
    eps: float = 0.01     # целевая точность сглаживания -> gamma_max = ln M / eps
    seed: int = 0


class TestProblem(nn.Module):
    """Все тензоры — буферы, поэтому .to(device) и .double() работают корректно."""

    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.M % 2 == 0, "M должно быть чётным"
        assert cfg.n % 2 == 0, "n чётное: lambda_max(H) = mu + 4*kappa ровно"
        self.cfg = cfg
        n, M = cfg.n, cfg.M
        i = np.arange(n)

        # гладкий периодический профиль, лежит строго внутри куба
        x_star = (0.50 * np.sin(2 * np.pi * i / n)
                  + 0.25 * np.cos(4 * np.pi * i / n)
                  + 0.10 * np.sin(6 * np.pi * i / n))

        # знакопеременный зигзаг, попарно противоположные ветви -> сумма ровно 0
        rows = []
        for j in range(M // 2):
            p = ((-1.0) ** i) * np.cos(2 * np.pi * (j + 1) * i / n)
            rows.append(cfg.A * p)
            rows.append(-cfg.A * p)
        Amat = np.stack(rows)                      # (M, n)
        assert np.allclose(Amat.sum(axis=0), 0.0, atol=1e-12)

        dt = torch.float64
        self.register_buffer('x_star', torch.tensor(x_star, dtype=dt))
        self.register_buffer('Amat', torch.tensor(Amat, dtype=dt))

        # lambda_max(Cov_uniform(a)) = lambda_max(A^T A / M), т.к. mean(a) = 0
        Cov = self.Amat.T @ self.Amat / M
        self.lam_cov = float(torch.linalg.eigvalsh(Cov)[-1].item())

    # ---------- линейные операторы ----------
    def D_matrix(self):
        n = self.cfg.n
        D = torch.zeros(n, n, dtype=self.x_star.dtype)
        for i in range(n):
            D[i, i] = -1.0
            D[i, (i + 1) % n] = 1.0
        return D

    def lap(self, y):
        """D^T D y = 2 y_i - y_{i-1} - y_{i+1} (циклически)."""
        return 2 * y - torch.roll(y, 1, dims=-1) - torch.roll(y, -1, dims=-1)

    # ---------- функции ----------
    def f0(self, y):
        Dy = torch.roll(y, -1, dims=-1) - y
        return 0.5 * self.cfg.mu * (y * y).sum(-1) + 0.5 * self.cfg.kappa * (Dy * Dy).sum(-1)

    def grad_f0(self, y):
        return self.cfg.mu * y + self.cfg.kappa * self.lap(y)

    def F(self, x):
        """(..., n) -> (..., M)"""
        y = x - self.x_star
        return self.f0(y).unsqueeze(-1) + y @ self.Amat.T

    def grad_F(self, x):
        """(..., n) -> (..., M, n)"""
        y = x - self.x_star
        return self.grad_f0(y).unsqueeze(-2) + self.Amat

    def phi_hard(self, x):
        return self.F(x).max(dim=-1).values

    def phi_gamma(self, x, gamma):
        gamma = torch.as_tensor(gamma, dtype=x.dtype, device=x.device)
        return torch.logsumexp(gamma * self.F(x), dim=-1) / gamma

    def weights(self, x, gamma):
        gamma = torch.as_tensor(gamma, dtype=x.dtype, device=x.device)
        return torch.softmax(gamma * self.F(x), dim=-1)

    def grad_phi_gamma(self, x, gamma):
        """Аналитический градиент: grad f0 + sum_m p_m a_m."""
        p = self.weights(x, gamma)
        return self.grad_f0(x - self.x_star) + p @ self.Amat

    def grad_hard(self, x):
        idx = self.F(x).argmax(dim=-1)
        return self.grad_f0(x - self.x_star) + self.Amat[idx]

    def certificate(self, x):
        """Нижняя граница Phi(x) >= f0(x - x*)."""
        return self.f0(x - self.x_star)

    # ---------- константы гладкости ----------
    def hess_max(self):
        return self.cfg.mu + 4 * self.cfg.kappa

    def lipschitz(self, gamma):
        """L_gamma = lambda_max(H) + gamma * lambda_max(Cov(a))."""
        return self.hess_max() + float(gamma) * self.lam_cov

    def gamma_target(self):
        return float(np.log(self.cfg.M) / self.cfg.eps)

    def project(self, x):
        return x.clamp(self.cfg.lo, self.cfg.hi)