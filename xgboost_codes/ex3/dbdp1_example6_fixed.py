import numpy as np
import math
import time
import csv
import json
import os

import torch
import torch.nn as nn


def run_dbdp1_experiment(
    d,
    T=1.0,
    n_samples=20000,
    N=100,
    seed_list=None,
    save=True,
):
    """
    Example 6 | DBDP1
    与 run_xgb_experiment(...) 保持同口径接口
    """
    if seed_list is None:
        seed_list = list(range(2025, 2035))

    # =========================================================
    # 全局参数（依赖 d）
    # =========================================================
    ht = T / N
    C = (d + 1) * (2 * d + 1) / 12.0
    X0 = 0.5 * np.ones(d, dtype=np.float32)
    sigma_sde = 1.0 / math.sqrt(d)
    time_steps = np.linspace(0.0, T, N + 1, dtype=np.float32)

    output_dir = f"fixed_seeds_results_example6_dbdp1_d{d}_N{N}_M{n_samples}"
    if save:
        os.makedirs(output_dir, exist_ok=True)

    # =========================================================
    # DBDP1 训练参数
    # 可按 d 调小/调大
    # =========================================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hidden_width = d + 10
    batch_size = 1000
    epochs_per_step = 80
    learning_rate = 1e-3
    weight_decay = 0.0

    # =========================================================
    # Example 6 解析解与真值
    # =========================================================
    def piecewise_phi(X):
        return np.where(X < 0, np.sin(X), X)

    def piecewise_phi_prime(X):
        return np.where(X < 0, np.cos(X), 1.0)

    def exact_y(t, X):
        sum_terms = np.sum(piecewise_phi(X), axis=1)
        sum_kX = np.sum(np.arange(1, d + 1, dtype=np.float32) * X, axis=1)
        return (T - t) / d * sum_terms + np.cos(sum_kX)

    def exact_z(t, X):
        phi_prime = piecewise_phi_prime(X)
        sum_kX = np.sum(np.arange(1, d + 1, dtype=np.float32) * X, axis=1)
        sin_term = np.sin(sum_kX)
        grad_u = (T - t) / d * phi_prime - sin_term[:, None] * np.arange(1, d + 1, dtype=np.float32)[None, :]
        return sigma_sde * grad_u

    true_y0 = float(exact_y(0.0, X0.reshape(1, -1))[0])
    true_z0_vec = exact_z(0.0, X0.reshape(1, -1))[0]
    true_z0_mean_abs = float(np.mean(np.abs(true_z0_vec)))

    # =========================================================
    # 驱动函数 f
    # =========================================================
    def fxg_torch(t, X, Y, Z):
        A = torch.mean(torch.where(X < 0, torch.sin(X), torch.zeros_like(X)), dim=1)
        B = torch.mean(torch.where(X >= 0, X, torch.zeros_like(X)), dim=1)
        coeff = torch.arange(1, d + 1, device=X.device, dtype=X.dtype).view(1, -1)
        sum_kX = torch.sum(coeff * X, dim=1)
        cos_term = C * torch.cos(sum_kX)
        return (1.0 + (T - float(t)) / (2.0 * d)) * A + B + cos_term

    # =========================================================
    # 状态路径生成
    # 返回 X_path 和 Brownian increments
    # X_{n+1} = X_n + sigma_sde * dW_n
    # =========================================================
    def generate_state_path(seed: int):
        rng = np.random.default_rng(seed)
        brownian_increments = math.sqrt(ht) * rng.standard_normal((n_samples, N, d)).astype(np.float32)
        state_increments = sigma_sde * brownian_increments

        X_path = np.zeros((n_samples, N + 1, d), dtype=np.float32)
        X_path[:, 0, :] = X0
        for n in range(N):
            X_path[:, n + 1, :] = X_path[:, n, :] + state_increments[:, n, :]
        return X_path, brownian_increments

    # =========================================================
    # 网络定义
    # U_i: R^d -> R
    # Z_i: R^d -> R^d
    # =========================================================
    class MLP(nn.Module):
        def __init__(self, in_dim, out_dim, hidden):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.Tanh(),
                nn.Linear(hidden, hidden),
                nn.Tanh(),
                nn.Linear(hidden, out_dim),
            )

        def forward(self, x):
            return self.net(x)

    class StepModel:
        def __init__(self, U_net, Z_net, x_mean, x_std):
            self.U_net = U_net
            self.Z_net = Z_net
            self.x_mean = x_mean.astype(np.float32)
            self.x_std = x_std.astype(np.float32)

        def _normalize_np(self, x_raw_np):
            return (x_raw_np.astype(np.float32) - self.x_mean) / self.x_std

        def predict_u(self, x_raw_np):
            x_norm = self._normalize_np(x_raw_np)
            x = torch.tensor(x_norm, dtype=torch.float32, device=device)
            with torch.no_grad():
                y = self.U_net(x).squeeze(-1)
            return y.detach().cpu().numpy()

        def predict_z(self, x_raw_np):
            x_norm = self._normalize_np(x_raw_np)
            x = torch.tensor(x_norm, dtype=torch.float32, device=device)
            with torch.no_grad():
                z = self.Z_net(x)
            return z.detach().cpu().numpy()

    # =========================================================
    # 单次运行
    # =========================================================
    def run_single(seed: int):
        start_time = time.time()

        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        X_path, brownian_increments = generate_state_path(seed)

        # 每个时刻一个 step model
        step_models = [None] * N

        # backward recursion: i = N-1, ..., 0
        for i in range(N - 1, -1, -1):
            t_i = time_steps[i]

            X_i_np = X_path[:, i, :].astype(np.float32)
            X_ip1_np = X_path[:, i + 1, :].astype(np.float32)
            dW_i_np = brownian_increments[:, i, :].astype(np.float32)

            # target = U_{i+1}(X_{i+1})
            if i == N - 1:
                target_next_np = exact_y(T, X_ip1_np).astype(np.float32)
            else:
                target_next_np = step_models[i + 1].predict_u(X_ip1_np).astype(np.float32)

            # 标准化
            x_mean = X_i_np.mean(axis=0, keepdims=True)
            x_std = X_i_np.std(axis=0, keepdims=True) + 1e-6
            X_i_norm_np = (X_i_np - x_mean) / x_std

            X_i_norm = torch.tensor(X_i_norm_np, dtype=torch.float32, device=device)
            X_i_raw = torch.tensor(X_i_np, dtype=torch.float32, device=device)
            dW_i = torch.tensor(dW_i_np, dtype=torch.float32, device=device)
            target_next = torch.tensor(target_next_np, dtype=torch.float32, device=device)

            U_net = MLP(in_dim=d, out_dim=1, hidden=hidden_width).to(device)
            Z_net = MLP(in_dim=d, out_dim=d, hidden=hidden_width).to(device)

            optimizer = torch.optim.Adam(
                list(U_net.parameters()) + list(Z_net.parameters()),
                lr=learning_rate,
                weight_decay=weight_decay,
            )

            n_train = X_i_norm.shape[0]

            for _ in range(epochs_per_step):
                perm = torch.randperm(n_train, device=device)

                for st in range(0, n_train, batch_size):
                    idx = perm[st: st + batch_size]

                    xb = X_i_norm[idx]
                    xb_raw = X_i_raw[idx]
                    dwb = dW_i[idx]
                    y_next_b = target_next[idx]

                    u_i = U_net(xb).squeeze(-1)
                    z_i = Z_net(xb)

                    f_i = fxg_torch(t_i, xb_raw, u_i, z_i)
                    martingale_term = torch.sum(z_i * dwb, dim=1)

                    pred_rhs = u_i - ht * f_i + martingale_term
                    loss = torch.mean((y_next_b - pred_rhs) ** 2)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

            step_models[i] = StepModel(
                U_net=U_net,
                Z_net=Z_net,
                x_mean=x_mean,
                x_std=x_std
            )

        # i=0 预测
        x0_batch = X0.reshape(1, -1).astype(np.float32)
        y0_pred = float(step_models[0].predict_u(x0_batch)[0])
        z0_pred_vec = step_models[0].predict_z(x0_batch)[0]

        err_y = abs(y0_pred - true_y0)
        err_z = float(np.mean(np.abs(z0_pred_vec - true_z0_vec)))

        return {
            "seed": seed,
            "y0": float(y0_pred),
            "err_y": float(err_y),
            "err_z": float(err_z),
            "time": float(time.time() - start_time),
        }

    # =========================================================
    # 固定 seeds 评估
    # =========================================================
    results = [run_single(seed) for seed in seed_list]

    errors_y = np.array([r["err_y"] for r in results], dtype=float)
    errors_z = np.array([r["err_z"] for r in results], dtype=float)
    cpu_times = np.array([r["time"] for r in results], dtype=float)

    stats = {
        "method": "DBDP1",
        "d": d,
        "T": T,
        "N": N,
        "n_samples": n_samples,
        "runs": len(seed_list),
        "seed_list": seed_list,
        "avg_err_y": float(errors_y.mean()),
        "std_err_y": float(errors_y.std(ddof=0)),
        "rel_l1_err_y": float(errors_y.mean() / abs(true_y0)),
        "avg_err_z": float(errors_z.mean()),
        "std_err_z": float(errors_z.std(ddof=0)),
        "rel_l1_err_z": float(errors_z.mean() / max(true_z0_mean_abs, 1e-15)),
        "avg_cpu": float(cpu_times.mean()),
        "total_time": float(cpu_times.sum()),
    }

    if save:
        # summary json
        with open(os.path.join(output_dir, "fixed_seeds_summary.json"), "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=4, ensure_ascii=False)

        # details csv
        with open(os.path.join(output_dir, "fixed_seeds_details.csv"), "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["run_idx", "seed", "y0", "err_y", "err_z", "time"])
            for idx, item in enumerate(results, 1):
                writer.writerow([
                    idx,
                    item["seed"],
                    f"{item['y0']:.10f}",
                    f"{item['err_y']:.10f}",
                    f"{item['err_z']:.10f}",
                    f"{item['time']:.10f}",
                ])

    return stats


if __name__ == "__main__":
    stats = run_dbdp1_experiment(d=40, T=1.0, n_samples=20000, N=100, seed_list=list(range(2025, 2035)), save=True)
    print(stats)