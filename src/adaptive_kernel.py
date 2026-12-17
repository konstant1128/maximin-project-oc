"""Этап 3. Адаптивное циркулянтное ядро d = C(w) g через БПФ.

w_hat(xi) > 0  =>  C симметрична, SPD  =>  <d,g> > 0 при g != 0.
Сложность O(n log n). Интерпретация: attention с трансляционно-инвариантными оценками.
"""
import torch
import torch.nn as nn
import torch.nn.functional as Fn


def parseval_mult(n, dtype=torch.float64):
    m = torch.full((n // 2 + 1,), 2.0, dtype=dtype)
    m[0] = 1.0
    if n % 2 == 0:
        m[-1] = 1.0
    return m


def inv_softplus(y):
    return torch.log(torch.expm1(y.clamp_min(1e-8)))


class CirculantKernel(nn.Module):
    """mode: 'identity' | 'static' | 'adaptive'."""

    def __init__(self, n, lam=None, mode='adaptive', beta=0.5, floor=1e-6):
        super().__init__()
        self.n, self.mode, self.floor = n, mode, floor
        nb = n // 2 + 1
        if lam is None:
            lam = torch.ones(nb, dtype=torch.float64)
        self.register_buffer('lam', lam.clone())
        self.register_buffer('mult', parseval_mult(n))
        self.theta = nn.Parameter(inv_softplus(1.0 / lam))
        self.beta = nn.Parameter(torch.tensor(float(beta)))

    def w_hat(self, g):
        if self.mode == 'identity':
            return torch.ones_like(self.theta)
        base = self.theta
        if self.mode == 'adaptive':
            G = torch.fft.rfft(g, dim=-1)
            e = torch.log(G.abs() ** 2 + 1e-30)
            z = e.mean(dim=-1, keepdim=True)
            base = base + Fn.softplus(self.beta) * (z - e)
        return Fn.softplus(base) + self.floor

    def forward(self, g):
        G = torch.fft.rfft(g, dim=-1)
        return torch.fft.irfft(self.w_hat(g) * G, n=self.n, dim=-1)

    def bounds(self, g):
        """Теоретические границы <d,g> из доказательства."""
        w = self.w_hat(g)
        nrm = (g * g).sum(dim=-1)
        return w.min() * nrm, w.max() * nrm

    

def oracle_w(pr, p, gamma):
    """Эталонный фильтр 1/(lambda + gamma*Var_p(a)) по несущим бинам.
    Использует внутренности вентиля — только как ориентир, не как w(g)."""
    n, M = pr.cfg.n, pr.cfg.M
    lam = torch.tensor([pr.cfg.mu + 4 * pr.cfg.kappa *
                        torch.sin(torch.tensor(torch.pi * b / n)) ** 2
                        for b in range(n // 2 + 1)], dtype=torch.float64)
    c2 = float(pr.Amat[0].norm()) ** 2
    denom = lam.clone()
    for j in range(M // 2):
        b = n // 2 - (j + 1)
        wq = p[2 * j] + p[2 * j + 1]
        dq = p[2 * j] - p[2 * j + 1]
        denom[b] = lam[b] + gamma * c2 * torch.clamp(wq - dq * dq, min=0.0)
    return 1.0 / denom


def circulant_from_w(w, n):
        """Плотная матрица A_ij = c[(i-j) mod n] по ЗАМОРОЖЕННОМУ спектру w (формат rfft)."""
        c = torch.fft.irfft(w, n=n)
        idx = (torch.arange(n)[:, None] - torch.arange(n)[None, :]) % n
        return c[idx]