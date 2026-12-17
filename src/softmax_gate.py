"""Этап 1. Softmax-вентиль как nn.Module и развёртка на K шагов.

SoftmaxGate  : (x, gamma) -> (Phi_gamma, p, grad Phi_gamma, F)
GateDescent  : K шагов = K слоёв; расписания gamma_k, eta_k,
               жёсткий вентиль (argmax), проекция на куб,
               опциональное ограничение на плоскость двух координат.

Логи пишутся detached, но сам x в цикле не detached — это нужно для этапа 4
(градиент через развёртку, create_graph=True).
"""
import torch
import torch.nn as nn


class SoftmaxGate(nn.Module):
    def __init__(self, problem):
        super().__init__()
        self.problem = problem

    def forward(self, x, gamma, hard=False):
        pr = self.problem
        F = pr.F(x)
        if hard:
            value = F.max(dim=-1).values
            idx = F.argmax(dim=-1)
            p = torch.zeros_like(F).scatter_(-1, idx.unsqueeze(-1), 1.0)
            grad = pr.grad_f0(x - pr.x_star) + pr.Amat[idx]
        else:
            g = torch.as_tensor(gamma, dtype=x.dtype, device=x.device)
            value = torch.logsumexp(g * F, dim=-1) / g
            p = torch.softmax(g * F, dim=-1)
            grad = pr.grad_f0(x - pr.x_star) + p @ pr.Amat
        return value, p, grad, F


class GateDescent(nn.Module):
    def __init__(self, problem, plane_idx=None):
        super().__init__()
        self.problem = problem
        self.gate = SoftmaxGate(problem)
        self.plane_idx = plane_idx

        if plane_idx is not None:
            n = problem.cfg.n
            B = torch.zeros(n, 2, dtype=problem.x_star.dtype)
            for col, i in enumerate(plane_idx):
                B[i, col] = 1.0
            self.register_buffer('B', B)
            self.register_buffer('c_lo', problem.cfg.lo - problem.x_star[list(plane_idx)])
            self.register_buffer('c_hi', problem.cfg.hi - problem.x_star[list(plane_idx)])
        else:
            self.B = None

    def to_plane(self, x):
        return (x - self.problem.x_star) @ self.B

    def from_plane(self, c):
        return self.problem.x_star + c @ self.B.T

    def forward(self, x0, gammas, etas, hard=False, project=True, record=True):
        pr = self.problem
        x = x0.clone()
        c = self.to_plane(x0) if self.B is not None else None
        logs = []

        for k in range(len(gammas)):
            gk, ek = gammas[k], etas[k]
            value, p, grad, F = self.gate(x, gk, hard=hard)

            if self.B is not None:
                c = c - ek * (grad @ self.B)
                if project:
                    c = torch.maximum(torch.minimum(c, self.c_hi), self.c_lo)
                x = self.from_plane(c)
            else:
                x = x - ek * grad
                if project:
                    x = pr.project(x)

            if record:
                top2 = torch.topk(F.detach(), 2, dim=-1).values
                ent = -(p.detach() * torch.log(p.detach().clamp_min(1e-300))).sum(-1)
                logs.append(dict(
                    phi=float(pr.phi_hard(x).detach()),
                    phi_gamma=float(value.detach()),
                    dist=float((x - pr.x_star).norm().detach()),
                    top1=int(F.detach().argmax(-1)),
                    gap=float((top2[..., 0] - top2[..., 1])),
                    gnorm=float(grad.detach().norm()),
                    entropy=float(ent),
                    x=x.detach().clone(),
                    c=c.detach().clone() if c is not None else None,
                ))

        return x, logs