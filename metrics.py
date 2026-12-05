"""Sample-level matrix entropy and approximate L1 Gromov-Wasserstein."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def vde(z):
    x = np.asarray(z, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected a finite N x D matrix with N,D >= 2")
    x = x - x.mean(axis=0)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    gram = x @ x.T if len(x) <= x.shape[1] else x.T @ x
    if np.trace(gram) <= 1e-12:
        raise ValueError("No variation in embeddings")
    eig = np.linalg.eigvalsh(gram / np.trace(gram)).clip(1e-12)
    eig /= eig.sum()
    raw = float(-eig @ np.log(eig))
    return raw, raw / np.log(min(x.shape))


def gw(z, u, iterations=20, device="cpu"):
    for x in (z, u):
        if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all() or np.any(~x.any(axis=1)):
            raise ValueError("Expected finite nonzero embeddings")
    dx, dy = map(angular_distance_matrix, (z, u))
    dx, _ = median_scale_match(dx, dy)
    return l1_gw_conditional_gradient(dx, dy, iterations, device=device)


def angular_distance_matrix(x, eps=1e-12):
    x = x.astype(np.float64, copy=False)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norms, eps)
    sim = np.clip(x @ x.T, -1.0 + 1e-7, 1.0 - 1e-7)
    d = np.arccos(sim)
    np.fill_diagonal(d, 0.0)
    return d.astype(np.float64)


def offdiag_median(d):
    n = d.shape[0]
    vals = d[~np.eye(n, dtype=bool)]
    vals = vals[np.isfinite(vals)]
    vals = vals[vals > 0]
    if vals.size == 0:
        return 1.0
    return float(np.median(vals))


def median_scale_match(dx, dy, eps=1e-12):
    sx = offdiag_median(dx)
    sy = offdiag_median(dy)
    scale = sy / max(sx, eps)
    return dx * scale, scale


def uniform_assignment_plan(cost):
    row_ind, col_ind = linear_sum_assignment(cost)
    n, m = cost.shape
    plan = np.zeros((n, m), dtype=np.float64)
    mass = 1.0 / n
    plan[row_ind, col_ind] = mass
    return plan


def l1_gw_gradient(dx, dy, t):
    """Gradient of sum |dx_ij-dy_kl| T_ik T_jl for symmetric distances."""
    n, m = t.shape
    grad = np.empty((n, m), dtype=np.float64)
    # For each visual anchor i, compute costs to all text anchors k.
    for i in range(n):
        # shape: (m, n, m), entry [k,j,l] = |dx[i,j] - dy[k,l]|
        diff = np.abs(dx[i][None, :, None] - dy[:, None, :])
        grad[i] = 2.0 * np.sum(diff * t[None, :, :], axis=(1, 2))
    return grad


def l1_gw_objective_from_gradient(t, grad):
    return float(0.5 * np.sum(t * grad))


def l1_gw_gradient_torch(dx_t, dy_t, t_t):
    # grad[i,k] = 2 * sum_{j,l} |dx[i,j] - dy[k,l]| T[j,l]
    import torch
    diff = torch.abs(dx_t[:, None, :, None] - dy_t[None, :, None, :])
    return 2.0 * torch.sum(diff * t_t[None, None, :, :], dim=(2, 3))


def l1_gw_objective_torch(t_t, grad_t):
    import torch
    return float((0.5 * torch.sum(t_t * grad_t)).detach().cpu().item())


def l1_gw_conditional_gradient(dx, dy, max_iter=30, tol=1e-9, device="cpu"):
    n, m = dx.shape[0], dy.shape[0]
    if n != m:
        raise ValueError("This lightweight solver expects equal sample counts.")

    if device != "cpu":
        import torch
        dx_t = torch.as_tensor(dx, dtype=torch.float32, device=device)
        dy_t = torch.as_tensor(dy, dtype=torch.float32, device=device)
        t_t = torch.full((n, m), 1.0 / (n * m), dtype=torch.float32, device=device)
        last_obj = None

        for it in range(max_iter):
            grad_t = l1_gw_gradient_torch(dx_t, dy_t, t_t)
            grad = grad_t.detach().cpu().numpy()
            s = uniform_assignment_plan(grad)
            s_t = torch.as_tensor(s, dtype=torch.float32, device=device)
            eta = 2.0 / (it + 2.0)
            t_t = (1.0 - eta) * t_t + eta * s_t
            obj = l1_gw_objective_torch(t_t, l1_gw_gradient_torch(dx_t, dy_t, t_t))
            if last_obj is not None and abs(obj - last_obj) < tol:
                break
            last_obj = obj

        return l1_gw_objective_torch(t_t, l1_gw_gradient_torch(dx_t, dy_t, t_t))

    t = np.full((n, m), 1.0 / (n * m), dtype=np.float64)
    last_obj = None

    for it in range(max_iter):
        grad = l1_gw_gradient(dx, dy, t)
        s = uniform_assignment_plan(grad)
        eta = 2.0 / (it + 2.0)
        t = (1.0 - eta) * t + eta * s
        obj = l1_gw_objective_from_gradient(t, l1_gw_gradient(dx, dy, t))
        if last_obj is not None and abs(obj - last_obj) < tol:
            break
        last_obj = obj

    grad = l1_gw_gradient(dx, dy, t)
    return l1_gw_objective_from_gradient(t, grad)
