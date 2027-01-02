import time
import torch


def _infer_routing_matrix(rm: torch.Tensor, dim_x: int, dim_y: int) -> torch.Tensor:
    """Ensure routing matrix A has shape (M, N^2) so A @ x = y."""
    if rm.shape == (dim_y, dim_x):
        return rm
    if rm.shape == (dim_x, dim_y):
        return rm.T
    raise ValueError(
        f"Routing matrix shape {tuple(rm.shape)} is incompatible with "
        f"dim_x={dim_x} and dim_y={dim_y}."
    )


def _build_temporal_laplacian(T: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """
    Build L = D_t^T D_t of shape (T, T) where (D_t x)_t = x_t - x_{t-1}.
    Returns zeros when T <= 1.
    """
    L = torch.zeros((T, T), device=device, dtype=dtype)
    if T <= 1:
        return L
    idx = torch.arange(T - 1, device=device)
    L[idx, idx] += 1.0
    L[idx + 1, idx + 1] += 1.0
    L[idx, idx + 1] -= 1.0
    L[idx + 1, idx] -= 1.0
    return L


def admm_qp_projection(
    x_diff: torch.Tensor,
    link_loads: torch.Tensor,
    rm: torch.Tensor,
    lambda_temp: float = 0.0,
    weighted: bool = False,
    eps: float = 1e-6,
    rho: float = 1.0,
    max_iters: int = 200,
    tol: float = 1e-5,
) -> tuple[torch.Tensor, dict]:
    """
    Solve:
        min_x  0.5 * sum w_j * (x_j - x_diff_j)^2 + lambda_temp * ||D_t x||_2^2
        s.t.   A x_t = y_t  (for each t),   x >= 0

    Args:
        x_diff:      (B, T, K) or (T, K) estimated traffic matrices in REAL units.
        link_loads:  (B, T, M) or (T, M) measured link loads in REAL units.
        rm:          (M, K) or (K, M) routing matrix A.
        lambda_temp: Weight on temporal smoothness ||D_t x||_2^2.
        weighted:    If False, unweighted L2 (w = 1).
                     If True, ratio-preserving weights w = 1 / (x_diff^2 + eps).
        eps:         Stability constant for weighted mode.
        rho:         ADMM penalty parameter.
        max_iters:   Maximum ADMM iterations.
        tol:         Stopping tolerance on primal/dual residuals.

    Returns:
        x_proj: Same shape as x_diff, projected onto Ax = y, x >= 0.
        info:   Dict with convergence stats (iters, primal_res, dual_res, link_res, runtime_s).
    """
    t0 = time.perf_counter()
    device = x_diff.device
    dtype = torch.float64  # float64 avoids ill-conditioning in weighted/KKT solves

    single_window = x_diff.ndim == 2
    if single_window:
        X0 = x_diff.unsqueeze(0).to(dtype)
        Y = link_loads.unsqueeze(0).to(dtype)
    elif x_diff.ndim == 3:
        X0 = x_diff.to(dtype)
        Y = link_loads.to(dtype)
    else:
        raise ValueError(f"Expected x_diff of shape (T, K) or (B, T, K), got {tuple(x_diff.shape)}")

    B, T, K = X0.shape
    M = Y.shape[-1]
    A = _infer_routing_matrix(rm.to(device=device, dtype=dtype), dim_x=K, dim_y=M)  # (M, K)

    # Diagonal weights W of shape (B, T, K)
    if weighted:
        W = 1.0 / (X0.pow(2) + eps)
    else:
        W = torch.ones_like(X0)

    # Temporal coupling:
    # We split: x = z, putting (Ax = y, data fidelity) in x-update
    # and (x >= 0, lambda_temp * ||D_t z||_2^2) in z-update?
    # Wait: z >= 0 with temporal smoothness is itself a constrained QP,
    # so instead we put (Ax = y) in x-update, (z >= 0) in z-update,
    # and handle lambda_temp cleanly inside the x-update via:
    #   (W + rho I + 2 lambda_temp L) x = W x0 + rho (z - u) - A^T nu,  A x = y.
    # For unweighted (W = 1) or any lambda_temp >= 0, the per-window linear system
    # decouples across the K OD-pairs when lambda_temp > 0? No, A couples K, L couples T.
    # Using a 2-block splitting:
    #   x-update: exact affine + data fidelity per timestep (tiny M x M solve!)
    #   s-update: exact temporal smoothing (tiny T x T solve!)
    #   z-update: exact non-negativity clamp z = max(0, ...)
    # Here we use the equivalent consensus ADMM over x = z_pos and x = z_temp,
    # which keeps EVERY subproblem exact, closed-form, and O(M^3 + T^3) instead of O((TK)^3).

    if lambda_temp <= 0.0:
        # Simple 2-block ADMM: x handles (Ax = y, data fidelity), z handles (z >= 0)
        d = W + rho  # (B, T, K)
        inv_d = 1.0 / d  # (B, T, K)

        Z = torch.clamp(X0, min=0.0)
        U = torch.zeros_like(X0)
        X = X0.clone()

        # Precompute Schur complement (A diag(inv_d) A^T) of shape (B, T, M, M)
        # Note: for unweighted, d is constant so we can factorize a single (M, M) matrix!
        if not weighted:
            inv_d_scalar = 1.0 / (1.0 + rho)
            S = (A @ A.T) * inv_d_scalar + 1e-12 * torch.eye(M, device=device, dtype=dtype)
            L_chol = torch.linalg.cholesky(S)  # (M, M)
        else:
            # Batch Cholesky per (B, T): S[b, t] = A diag(inv_d[b, t]) A^T
            A_scaled = A.unsqueeze(0).unsqueeze(0) * inv_d.unsqueeze(-2)  # (B, T, M, K)
            S = A_scaled @ A.T  # (B, T, M, M)
            S = S + 1e-12 * torch.eye(M, device=device, dtype=dtype)
            L_chol = torch.linalg.cholesky(S)  # (B, T, M, M)

        primal_res = float("inf")
        dual_res = float("inf")
        it = 0

        for it in range(1, max_iters + 1):
            rhs = W * X0 + rho * (Z - U)          # (B, T, K)
            x_unc = rhs * inv_d                   # (B, T, K)
            r = (x_unc @ A.T) - Y                 # (B, T, M)

            if not weighted:
                nu = torch.cholesky_solve(r.reshape(-1, M).T, L_chol).T.reshape(B, T, M)
            else:
                nu = torch.cholesky_solve(r.unsqueeze(-1), L_chol).squeeze(-1)

            X = x_unc - (nu @ A) * inv_d          # (B, T, K)

            Z_prev = Z
            Z = torch.clamp(X + U, min=0.0)
            U = U + (X - Z)

            primal_res = float((X - Z).norm() / (X.norm() + 1e-12))
            dual_res = float((rho * (Z - Z_prev)).norm() / ((rho * U).norm() + 1e-12))
            if primal_res < tol and dual_res < tol:
                break

    else:
        # 3-block consensus ADMM (parallelizable exact subproblems):
        #   x-update: min 0.5 ||x - x0||_W^2 + rho * ||x - (z_pos + z_temp)/2 + u||^2  s.t. Ax = y
        #   z_pos:    max(0, x + u_pos)
        #   z_temp:   min lambda_temp ||D_t z_temp||^2 + (rho/2) ||z_temp - (x + u_temp)||^2
        L_t = _build_temporal_laplacian(T, device=device, dtype=dtype)  # (T, T)
        M_temp = 2.0 * lambda_temp * L_t + rho * torch.eye(T, device=device, dtype=dtype)
        L_temp_chol = torch.linalg.cholesky(M_temp)  # (T, T)

        d = W + 2.0 * rho
        inv_d = 1.0 / d

        if not weighted:
            inv_d_scalar = 1.0 / (1.0 + 2.0 * rho)
            S = (A @ A.T) * inv_d_scalar + 1e-12 * torch.eye(M, device=device, dtype=dtype)
            L_chol = torch.linalg.cholesky(S)
        else:
            A_scaled = A.unsqueeze(0).unsqueeze(0) * inv_d.unsqueeze(-2)
            S = A_scaled @ A.T + 1e-12 * torch.eye(M, device=device, dtype=dtype)
            L_chol = torch.linalg.cholesky(S)

        Z_pos = torch.clamp(X0, min=0.0)
        Z_temp = X0.clone()
        U_pos = torch.zeros_like(X0)
        U_temp = torch.zeros_like(X0)
        X = X0.clone()

        primal_res = float("inf")
        dual_res = float("inf")
        it = 0

        for it in range(1, max_iters + 1):
            # x-update (exact Ax = y)
            rhs = W * X0 + rho * (Z_pos - U_pos) + rho * (Z_temp - U_temp)
            x_unc = rhs * inv_d
            r = (x_unc @ A.T) - Y

            if not weighted:
                nu = torch.cholesky_solve(r.reshape(-1, M).T, L_chol).T.reshape(B, T, M)
            else:
                nu = torch.cholesky_solve(r.unsqueeze(-1), L_chol).squeeze(-1)

            X = x_unc - (nu @ A) * inv_d

            # z_pos update (exact x >= 0)
            Z_pos_prev = Z_pos
            Z_pos = torch.clamp(X + U_pos, min=0.0)

            # z_temp update (exact temporal smoothness across T)
            Z_temp_prev = Z_temp
            rhs_temp = rho * (X + U_temp)  # (B, T, K)
            # Solve M_temp @ Z_temp = rhs_temp along dim=1 (T)
            Z_temp = torch.cholesky_solve(
                rhs_temp.permute(0, 2, 1).reshape(-1, T).T, L_temp_chol
            ).T.reshape(B, K, T).permute(0, 2, 1)

            # Dual updates
            U_pos = U_pos + (X - Z_pos)
            U_temp = U_temp + (X - Z_temp)

            p1 = (X - Z_pos).norm()
            p2 = (X - Z_temp).norm()
            d1 = (rho * (Z_pos - Z_pos_prev)).norm()
            d2 = (rho * (Z_temp - Z_temp_prev)).norm()
            denom = X.norm() + 1e-12
            primal_res = float(torch.sqrt(p1**2 + p2**2) / denom)
            dual_res = float(torch.sqrt(d1**2 + d2**2) / denom)

            if primal_res < tol and dual_res < tol:
                break

    # Final safety clamp? Keep X as-is so you can inspect true non-negativity gap,
    # or return Z_pos which is strictly >= 0. Here we return Z_pos (exact >= 0) and report link_res.
    X_out = Z_pos if lambda_temp > 0.0 else Z
    link_res_max = float(((X_out @ A.T) - Y).abs().max())
    link_res_mean = float(((X_out @ A.T) - Y).abs().mean())
    min_val = float(X_out.min())

    if single_window:
        X_out = X_out.squeeze(0)

    info = {
        "iters": it,
        "primal_res": primal_res,
        "dual_res": dual_res,
        "link_res_max": link_res_max,
        "link_res_mean": link_res_mean,
        "min_val": min_val,
        "runtime_s": time.perf_counter() - t0,
    }
    return X_out.to(x_diff.dtype), info


if __name__ == "__main__":
    # Self-test on a synthetic GÉANT-like problem (B=4, T=12, K=529, M=97)
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, T, K, M = 4, 12, 529, 97

    A = (torch.rand(M, K, device=device) < 0.1).float()
    X_true = torch.rand(B, T, K, device=device).pow(2) * 100.0  # skewed elephant/mouse
    Y = X_true @ A.T
    # Corrupted x_diff with some negatives and noise
    X_diff = X_true + torch.randn_like(X_true) * 10.0

    for label, kwargs in [
        ("Unweighted (lam=0.0)", dict(weighted=False, lambda_temp=0.0)),
        ("Unweighted (lam=0.5)", dict(weighted=False, lambda_temp=0.5)),
        ("Weighted   (lam=0.0)", dict(weighted=True, lambda_temp=0.0)),
        ("Weighted   (lam=0.5)", dict(weighted=True, lambda_temp=0.5)),
    ]:
        X_proj, info = admm_qp_projection(X_diff, Y, A, **kwargs)
        print(
            f"{label} | iters={info['iters']:3d} | "
            f"link_max={info['link_res_max']:.2e} | min={info['min_val']:.4f} | "
            f"time={info['runtime_s']:.3f}s"
        )