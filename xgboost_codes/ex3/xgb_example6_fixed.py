import numpy as np
import xgboost as xgb
import math
import time
import csv
import json
import os
import argparse

np.set_printoptions(precision=6, suppress=True)


def run_xgb_experiment(
    d,
    T=1.0,
    n_samples=20000,
    N=100,
    seed_list=None,
    save=True,
    output_root=".",
    verbose=True,
    verbose_first_diag=True,
):
    """
    Example 6 | XGB-K1
    支持任意 d 的固定 seeds 实验函数

    返回:
        stats: dict
    """
    if seed_list is None:
        seed_list = list(range(2025, 2035))

    # =========================================================
    # 全局参数（依赖 d）
    # =========================================================
    ht = T / N
    C = (d + 1) * (2 * d + 1) / 12.0
    X0 = 0.5 * np.ones(d, dtype=float)
    sigma_sde = 1.0 / math.sqrt(d)

    K = 1
    alphayiba = [1.0]
    alpha = [0.5, 0.5]
    beta = [1.0]

    time_steps = np.linspace(0.0, T, N + 1)

    output_dir = os.path.join(
        output_root,
        f"fixed_seeds_results_example6_k1_d{d}_N{N}_M{n_samples}"
    )
    if save:
        os.makedirs(output_dir, exist_ok=True)

    # =========================================================
    # XGBoost 参数
    # =========================================================
    xgb_params = dict(
        n_estimators=12,
        learning_rate=0.1,
        max_depth=2,
        subsample=0.75,
        colsample_bytree=0.8,
        gamma=0.1,
        reg_alpha=0.01,
        reg_lambda=1.0,
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=-1,
        verbosity=0
    )

    def make_model(seed: int) -> xgb.XGBRegressor:
        return xgb.XGBRegressor(**xgb_params, random_state=seed)

    # =========================================================
    # Example 6 解析解与真值
    # =========================================================
    def piecewise_phi(X):
        """
        φ(x) = sin(x), x<0
             = x,      x>=0
        """
        return np.where(X < 0, np.sin(X), X)

    def piecewise_phi_prime(X):
        """
        φ'(x) = cos(x), x<0
              = 1,      x>=0
        """
        return np.where(X < 0, np.cos(X), 1.0)

    def exact_y(t, X):
        """
        Y_t = (T-t)/d * sum_k φ(X_t^k) + cos(sum_k k X_t^k)
        X shape = (n_samples, d)
        return shape = (n_samples,)
        """
        sum_terms = np.sum(piecewise_phi(X), axis=1)
        sum_kX = np.sum(np.arange(1, d + 1) * X, axis=1)
        return (T - t) / d * sum_terms + np.cos(sum_kX)

    def exact_z(t, X):
        """
        Z_t = sigma_sde * grad_x u(t, X_t)

        grad_j u = (T-t)/d * φ'(x_j) - j * sin(sum_k k x_k)
        """
        phi_prime = piecewise_phi_prime(X)
        sum_kX = np.sum(np.arange(1, d + 1) * X, axis=1)
        sin_term = np.sin(sum_kX)

        grad_u = (T - t) / d * phi_prime - sin_term[:, None] * np.arange(1, d + 1)[None, :]
        return sigma_sde * grad_u

    true_y0 = float(exact_y(0.0, X0.reshape(1, -1))[0])
    true_z0_vec = exact_z(0.0, X0.reshape(1, -1))[0]
    true_z0_mean_abs = float(np.mean(np.abs(true_z0_vec)))

    # =========================================================
    # 驱动函数 f
    # =========================================================
    def fxg(t, X, Y, Z):
        """
        X shape = (n_samples, d)
        Y shape = (n_samples,)
        Z shape = (n_samples, d) 或兼容广播
        """
        A = np.mean(np.where(X < 0, np.sin(X), 0.0), axis=1)
        B = np.mean(np.where(X >= 0, X, 0.0), axis=1)
        sum_kX = np.sum(np.arange(1, d + 1) * X, axis=1)
        cos_term = C * np.cos(sum_kX)

        result = (
            (1.0 + (T - t) / (2.0 * d)) * A
            + B
            + cos_term
        )
        return result

    # =========================================================
    # 状态路径生成
    # X_0, X_1, ..., X_N
    # =========================================================
    def generate_state_path(seed: int):
        rng = np.random.default_rng(seed)
        state_increments = sigma_sde * math.sqrt(ht) * rng.standard_normal((n_samples, N, d))

        X_path = np.zeros((n_samples, N + 1, d), dtype=float)
        X_path[:, 0, :] = X0

        for n in range(N):
            X_path[:, n + 1, :] = X_path[:, n, :] + state_increments[:, n, :]

        return X_path, state_increments

    # =========================================================
    # 单次运行
    # =========================================================
    def run_single(seed: int, verbose_diag: bool = False):
        start_time = time.time()

        X_path, state_increments = generate_state_path(seed)

        Y_pi = np.zeros((n_samples, N + 1), dtype=float)
        Z_pi = np.zeros((n_samples, N + 1, d), dtype=float)

        # terminal
        Y_pi[:, N] = exact_y(T, X_path[:, N, :])
        Z_pi[:, N, :] = exact_z(T, X_path[:, N, :])

        y0_pred = None
        z0_pred_vec = None

        # backward recursion: i = N-1, ..., 1
        for i in range(N - 1, 0, -1):
            t = time_steps[i]
            t_next = time_steps[i + 1]

            X_i = X_path[:, i, :].astype(float)
            X_ip1 = X_path[:, i + 1, :].astype(float)

            # Step A: predict Ybar_i
            f_next = fxg(t_next, X_ip1, Y_pi[:, i + 1], Z_pi[:, i + 1, :])
            y_bar_target = Y_pi[:, i + 1] + alphayiba[0] * ht * f_next

            model_ybar = make_model(seed + 1000 + i)
            model_ybar.fit(X_i, y_bar_target)
            y_bar_pred = model_ybar.predict(X_i)

            # Step B: predict Z_i (component-wise regression)
            z_target = beta[0] * Y_pi[:, i + 1].reshape(-1, 1) * state_increments[:, i, :] / ht

            for dim in range(d):
                model_z_dim = make_model(seed + 2000 + i * 100 + dim)
                model_z_dim.fit(X_i, z_target[:, dim])
                Z_pi[:, i, dim] = model_z_dim.predict(X_i)

            # Step C: update Y_i
            f_curr = fxg(t, X_i, y_bar_pred, Z_pi[:, i, :])
            y_target = (
                Y_pi[:, i + 1]
                + alpha[0] * ht * f_curr
                + alpha[1] * ht * f_next
            )

            model_y = make_model(seed + 3000 + i)
            model_y.fit(X_i, y_target)
            Y_pi[:, i] = model_y.predict(X_i)

            if verbose_diag and i == N - 1:
                print(f"\n[diagnostics | seed={seed}]")
                print(f"mean(Y_T)         = {np.mean(Y_pi[:, N]):.6f}")
                print(f"mean(||Z_T||_1)   = {np.mean(np.sum(np.abs(Z_pi[:, N, :]), axis=1)):.6f}")
                print(f"mean(y_bar_tgt)   = {np.mean(y_bar_target):.6f}")
                print(f"mean(f_next)      = {np.mean(f_next):.6f}")
                print(f"mean(y_target)    = {np.mean(y_target):.6f}")

        # final step: i = 0
        X_0_batch = X_path[:, 0, :]
        X_1_batch = X_path[:, 1, :]

        f_next = fxg(time_steps[1], X_1_batch, Y_pi[:, 1], Z_pi[:, 1, :])
        y_bar_target = Y_pi[:, 1] + alphayiba[0] * ht * f_next
        y_bar_pred0 = float(np.mean(y_bar_target))

        z_target0 = beta[0] * Y_pi[:, 1].reshape(-1, 1) * state_increments[:, 0, :] / ht
        z0_pred_vec = np.mean(z_target0, axis=0)

        f_curr0 = fxg(
            time_steps[0],
            X_0_batch,
            np.full(n_samples, y_bar_pred0),
            np.repeat(z0_pred_vec.reshape(1, -1), n_samples, axis=0)
        )

        y_target0 = Y_pi[:, 1] + alpha[0] * ht * f_curr0 + alpha[1] * ht * f_next
        y0_pred = float(np.mean(y_target0))

        # errors
        err_y = abs(y0_pred - true_y0)
        err_z = float(np.mean(np.abs(z0_pred_vec - true_z0_vec)))
        z0_mean_abs = float(np.mean(np.abs(z0_pred_vec)))
        run_time = time.time() - start_time

        return {
            "seed": seed,
            "y0": float(y0_pred),
            "z0_mean_abs": float(z0_mean_abs),
            "z0_vec": z0_pred_vec.tolist(),
            "err_y": float(err_y),
            "err_z": float(err_z),
            "time": float(run_time)
        }

    # =========================================================
    # 固定 seeds 评估
    # =========================================================
    results = []

    if verbose:
        print("=" * 72)
        print("Example 6 | fixed seeds | XGB-K1")
        print(f"d={d}, T={T}, N={N}, samples={n_samples}")
        print(f"true_y0={true_y0:.6f}")
        print(f"true_z0_mean_abs={true_z0_mean_abs:.6f}")
        print(f"SEED_LIST={seed_list}")
        print("=" * 72)

    total_start = time.time()

    for idx, seed in enumerate(seed_list, 1):
        out = run_single(seed, verbose_diag=(verbose_first_diag and idx == 1))
        results.append(out)

        if verbose:
            print(
                f"[XGB-K1 | {idx:02d}/{len(seed_list)}] "
                f"Seed={seed} | "
                f"Y0={out['y0']:.6f} | "
                f"Z0_mean_abs={out['z0_mean_abs']:.6f} | "
                f"err_y={out['err_y']:.6f} | "
                f"err_z={out['err_z']:.6f} | "
                f"time={out['time']:.2f}s"
            )

    errors_y = np.array([r["err_y"] for r in results], dtype=float)
    errors_z = np.array([r["err_z"] for r in results], dtype=float)
    cpu_times = np.array([r["time"] for r in results], dtype=float)

    stats = {
        "method": "XGB-K1",
        "K": K,
        "d": d,
        "T": T,
        "N": N,
        "n_samples": n_samples,
        "runs": len(seed_list),
        "seed_list": list(seed_list),
        "true_y0": float(true_y0),
        "true_z0_mean_abs": float(true_z0_mean_abs),

        "max_err_y": float(errors_y.max()),
        "min_err_y": float(errors_y.min()),
        "avg_err_y": float(errors_y.mean()),
        "std_err_y": float(errors_y.std(ddof=0)),
        "rel_l1_err_y": float(errors_y.mean() / abs(true_y0)),

        "max_err_z": float(errors_z.max()),
        "min_err_z": float(errors_z.min()),
        "avg_err_z": float(errors_z.mean()),
        "std_err_z": float(errors_z.std(ddof=0)),
        "rel_l1_err_z": float(errors_z.mean() / max(true_z0_mean_abs, 1e-15)),

        "avg_cpu": float(cpu_times.mean()),
        "total_time": float(time.time() - total_start),
        "details": results
    }

    # =========================================================
    # 保存
    # =========================================================
    if save:
        details_csv = os.path.join(output_dir, "fixed_seeds_details.csv")
        with open(details_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                "run_idx", "seed", "y0", "z0_mean_abs", "err_y", "err_z", "time"
            ])
            for run_idx, item in enumerate(stats["details"], 1):
                writer.writerow([
                    run_idx,
                    item["seed"],
                    f"{item['y0']:.10f}",
                    f"{item['z0_mean_abs']:.10f}",
                    f"{item['err_y']:.10f}",
                    f"{item['err_z']:.10f}",
                    f"{item['time']:.10f}",
                ])

        summary_csv = os.path.join(output_dir, "fixed_seeds_summary.csv")
        with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                "method", "K", "d", "T", "N", "n_samples", "runs",
                "max_err_y", "min_err_y", "avg_err_y", "std_err_y", "rel_l1_err_y",
                "max_err_z", "min_err_z", "avg_err_z", "std_err_z", "rel_l1_err_z",
                "avg_cpu", "total_time"
            ])
            writer.writerow([
                stats["method"], stats["K"], stats["d"], stats["T"], stats["N"], stats["n_samples"], stats["runs"],
                f"{stats['max_err_y']:.10f}",
                f"{stats['min_err_y']:.10f}",
                f"{stats['avg_err_y']:.10f}",
                f"{stats['std_err_y']:.10f}",
                f"{stats['rel_l1_err_y']:.10f}",
                f"{stats['max_err_z']:.10f}",
                f"{stats['min_err_z']:.10f}",
                f"{stats['avg_err_z']:.10f}",
                f"{stats['std_err_z']:.10f}",
                f"{stats['rel_l1_err_z']:.10f}",
                f"{stats['avg_cpu']:.10f}",
                f"{stats['total_time']:.10f}",
            ])

        summary_json = os.path.join(output_dir, "fixed_seeds_summary.json")
        summary_meta = {k: v for k, v in stats.items() if k != "details"}
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(summary_meta, f, indent=4, ensure_ascii=False)

        if verbose:
            print(f"\n[保存完成] 详细记录: {details_csv}")
            print(f"[保存完成] 单行汇总: {summary_csv}")
            print(f"[保存完成] 汇总 JSON: {summary_json}")

    if verbose:
        print("\n" + "=" * 72)
        print("评估完成统计汇总")
        print("=" * 72)
        print(f"Avg.err(Y): {stats['avg_err_y']:.6f} ± {stats['std_err_y']:.6f}")
        print(f"Rel.err(Y): {stats['rel_l1_err_y']:.6%}")
        print(f"Avg.err(Z): {stats['avg_err_z']:.6f} ± {stats['std_err_z']:.6f}")
        print(f"Rel.err(Z): {stats['rel_l1_err_z']:.6%}")
        print(f"Avg CPU   : {stats['avg_cpu']:.4f}s")
        print(f"Total time: {stats['total_time']:.2f}s")
        print("=" * 72)

    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Example 6 | XGB-K1 | fixed seeds")
    parser.add_argument("--d", type=int, default=40, help="problem dimension")
    parser.add_argument("--T", type=float, default=1.0, help="terminal time")
    parser.add_argument("--N", type=int, default=100, help="number of time steps")
    parser.add_argument("--M", type=int, default=20000, help="number of samples")
    parser.add_argument("--seed_start", type=int, default=2025, help="first seed")
    parser.add_argument("--runs", type=int, default=10, help="number of runs")
    parser.add_argument("--output_root", type=str, default=".", help="root directory for outputs")
    args = parser.parse_args()

    seed_list = list(range(args.seed_start, args.seed_start + args.runs))

    run_xgb_experiment(
        d=args.d,
        T=args.T,
        n_samples=args.M,
        N=args.N,
        seed_list=seed_list,
        save=True,
        output_root=args.output_root,
        verbose=True,
        verbose_first_diag=True,
    )