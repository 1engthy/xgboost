import numpy as np
import xgboost as xgb
import math
import time
import csv
import json
import os

np.set_printoptions(precision=6, suppress=True)

# =========================================================
# 全局参数
# =========================================================
d = 80
T = 1.0
n_samples = 10000
n_steps = 10
N = n_steps

x0 = 1.0
mu = 0.2 / d
sigma = 1.0 / math.sqrt(d)

K = 4
ht = T / N
time_steps = np.linspace(0.0, T, N + 1)

# K=4 系数
# Adams-Bashforth 4-step
alphayiba = [55.0 / 24.0, -59.0 / 24.0, 37.0 / 24.0, -9.0 / 24.0]

# Adams-Moulton 5-point
alpha = [251.0 / 720.0, 646.0 / 720.0, -264.0 / 720.0, 106.0 / 720.0, -19.0 / 720.0]

# 每个 base_seed 内部运行次数
runs = 10

# 固定一个 base_seed，去掉最外层搜索
BASE_SEED = 2025

# 是否打印第一条 seed 的诊断
PRINT_DIAG = True

OUTPUT_DIR = "seed_search_results_example2_k4"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 真值
true_y0 = math.exp(T / 2.0) * math.cos(x0 * d)
true_z0 = -sigma * math.exp(T / 2.0) * math.sin(x0 * d)


# =========================================================
# XGBoost 参数
# =========================================================
xgb_params = dict(
    n_estimators=7,
    learning_rate=0.1,
    max_depth=4,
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
# 数学辅助
# =========================================================
def solve_beta_coefficients(K: int, ht: float):
    """
    A * (beta*h) = e1
    """
    A = np.zeros((K + 1, K + 1), dtype=float)
    A[0, :] = 1.0
    for r in range(1, K + 1):
        for j in range(1, K + 1):
            A[r, j] = float(j ** r)

    b = np.zeros(K + 1, dtype=float)
    b[1] = 1.0

    beta_h = np.linalg.solve(A, b)
    beta = beta_h / ht
    return beta


beta = solve_beta_coefficients(K=K, ht=ht)
print(f"K={K} beta coefficients: {beta}")


def fxg(x_state, t, y, z):
    """
    x_state: shape = (n_samples,)
    y, z   : shape = (n_samples,)
    """
    term1 = (
        np.cos(d * x_state) * (np.exp((T - t) / 2.0) + 0.5)
        + 0.2 * np.sin(d * x_state)
    ) * np.exp((T - t) / 2.0)

    term2 = -0.5 * (np.cos(d * x_state) * np.sin(d * x_state) * np.exp(T - t)) ** 2
    term3 = (1.0 / (2.0 * d)) * (y * d * z) ** 2

    return term1 + term2 + term3


# =========================================================
# 状态路径生成
# =========================================================
def generate_state_path(seed: int):
    rng = np.random.default_rng(seed)

    brownian_increments = math.sqrt(ht) * rng.standard_normal((n_samples, N))

    X_path = np.zeros((n_samples, N + 1), dtype=float)
    X_path[:, 0] = x0

    for n in range(N):
        X_path[:, n + 1] = X_path[:, n] + mu * ht + sigma * brownian_increments[:, n]

    return X_path, rng


# =========================================================
# 单次运行：K=4
# 需要启动 Y_{N-3}, Y_{N-2}, Y_{N-1}, Y_N
# =========================================================
def run_single(seed: int, verbose_diag: bool = False):
    start_time = time.time()

    X_path, rng = generate_state_path(seed)

    Y_pi = np.zeros((n_samples, N + 1), dtype=float)
    Z_pi = np.zeros((n_samples, N + 1), dtype=float)

    # -----------------------------------------------------
    # 启动值：K=4，需要 N-3, N-2, N-1, N 四层
    # -----------------------------------------------------
    x_nm3 = X_path[:, N - 3]
    x_nm2 = X_path[:, N - 2]
    x_nm1 = X_path[:, N - 1]
    x_n = X_path[:, N]

    Y_pi[:, N - 3] = np.cos(d * x_nm3) * np.exp((T - time_steps[N - 3]) / 2.0)
    Z_pi[:, N - 3] = -sigma * np.sin(d * x_nm3) * np.exp((T - time_steps[N - 3]) / 2.0)

    Y_pi[:, N - 2] = np.cos(d * x_nm2) * np.exp((T - time_steps[N - 2]) / 2.0)
    Z_pi[:, N - 2] = -sigma * np.sin(d * x_nm2) * np.exp((T - time_steps[N - 2]) / 2.0)

    Y_pi[:, N - 1] = np.cos(d * x_nm1) * np.exp((T - time_steps[N - 1]) / 2.0)
    Z_pi[:, N - 1] = -sigma * np.sin(d * x_nm1) * np.exp((T - time_steps[N - 1]) / 2.0)

    Y_pi[:, N] = np.cos(d * x_n) * np.exp((T - time_steps[N]) / 2.0)
    Z_pi[:, N] = -sigma * np.sin(d * x_n) * np.exp((T - time_steps[N]) / 2.0)

    y0_pred = None
    z0_pred = None

    # -----------------------------------------------------
    # backward recursion: i = N-K, ..., 1
    # K=4 -> i = N-4, ..., 1
    # -----------------------------------------------------
    for i in range(N - K, 0, -1):
        X_i = X_path[:, i].reshape(-1, 1).astype(float)

        # -------------------------
        # Step A: 预测 Ybar_i
        # -------------------------
        f_ip1 = fxg(X_path[:, i + 1], time_steps[i + 1], Y_pi[:, i + 1], Z_pi[:, i + 1])
        f_ip2 = fxg(X_path[:, i + 2], time_steps[i + 2], Y_pi[:, i + 2], Z_pi[:, i + 2])
        f_ip3 = fxg(X_path[:, i + 3], time_steps[i + 3], Y_pi[:, i + 3], Z_pi[:, i + 3])
        f_ip4 = fxg(X_path[:, i + 4], time_steps[i + 4], Y_pi[:, i + 4], Z_pi[:, i + 4])

        y_bar_target = (
            Y_pi[:, i + 1]
            + alphayiba[0] * ht * f_ip1
            + alphayiba[1] * ht * f_ip2
            + alphayiba[2] * ht * f_ip3
            + alphayiba[3] * ht * f_ip4
        )

        model_ybar = make_model(seed + 1000 + i)
        model_ybar.fit(X_i, y_bar_target)
        y_bar_pred = model_ybar.predict(X_i)

        # -------------------------
        # Step B: 预测 Z_i
        # 按 K=4 形式构造 target
        # -------------------------
        z_noise_1 = math.sqrt(ht) * rng.standard_normal(n_samples)
        z_noise_2 = math.sqrt(2.0 * ht) * rng.standard_normal(n_samples)
        z_noise_3 = math.sqrt(3.0 * ht) * rng.standard_normal(n_samples)
        z_noise_4 = math.sqrt(4.0 * ht) * rng.standard_normal(n_samples)

        z_target = (
            beta[1] * Y_pi[:, i + 1] * z_noise_1
            + beta[2] * Y_pi[:, i + 2] * z_noise_2
            + beta[3] * Y_pi[:, i + 3] * z_noise_3
            + beta[4] * Y_pi[:, i + 4] * z_noise_4
        )

        model_z = make_model(seed + 2000 + i)
        model_z.fit(X_i, z_target)
        z_pred = model_z.predict(X_i)
        Z_pi[:, i] = z_pred

        # -------------------------
        # Step C: 更新 Y_i
        # -------------------------
        f_curr = fxg(X_path[:, i], time_steps[i], y_bar_pred, Z_pi[:, i])

        y_target = (
            Y_pi[:, i + 1]
            + alpha[0] * ht * f_curr
            + alpha[1] * ht * f_ip1
            + alpha[2] * ht * f_ip2
            + alpha[3] * ht * f_ip3
            + alpha[4] * ht * f_ip4
        )

        model_y = make_model(seed + 3000 + i)
        model_y.fit(X_i, y_target)
        y_pred = model_y.predict(X_i)
        Y_pi[:, i] = y_pred

        # 在 i=1 时，对 x0 做预测
        if i == 1:
            x_init = np.array([[x0]], dtype=float)
            z0_pred = float(model_z.predict(x_init)[0])
            y0_pred = float(model_y.predict(x_init)[0])

        if verbose_diag and i == N - K:
            print(f"\n[diagnostics | seed={seed}]")
            print(f"mean(Y_N-3)       = {np.mean(Y_pi[:, N-3]):.6f}")
            print(f"mean(Z_N-3)       = {np.mean(Z_pi[:, N-3]):.6f}")
            print(f"mean(Y_N-2)       = {np.mean(Y_pi[:, N-2]):.6f}")
            print(f"mean(Z_N-2)       = {np.mean(Z_pi[:, N-2]):.6f}")
            print(f"mean(Y_N-1)       = {np.mean(Y_pi[:, N-1]):.6f}")
            print(f"mean(Z_N-1)       = {np.mean(Z_pi[:, N-1]):.6f}")
            print(f"mean(Y_N)         = {np.mean(Y_pi[:, N]):.6f}")
            print(f"mean(Z_N)         = {np.mean(Z_pi[:, N]):.6f}")
            print(f"mean(y_bar_tgt)   = {np.mean(y_bar_target):.6f}")
            print(f"mean(z_target)    = {np.mean(z_target):.6f}")
            print(f"mean(y_target)    = {np.mean(y_target):.6f}")

    err_y = abs(y0_pred - true_y0)
    err_z = abs(z0_pred - true_z0)
    run_time = time.time() - start_time

    return {
        "seed": seed,
        "y0": float(y0_pred),
        "z0": float(z0_pred),
        "err_y": float(err_y),
        "err_z": float(err_z),
        "time": float(run_time)
    }


# =========================================================
# 对单个 base_seed 跑一整轮 10 次
# =========================================================
def evaluate_base_seed(base_seed: int, print_diag: bool = False):
    run_details = []

    print("\n" + "=" * 72)
    print(f"评估 base_seed = {base_seed}")
    print("=" * 72)

    for k in range(runs):
        seed = base_seed + k
        result = run_single(seed, verbose_diag=(print_diag and k == 0))
        run_details.append(result)

        print(
            f"[base_seed={base_seed} | Run {k + 1:02d}/{runs}] "
            f"Seed={result['seed']} | "
            f"Y0={result['y0']:.6f} | "
            f"Z0={result['z0']:.6f} | "
            f"err_y={result['err_y']:.6f} | "
            f"err_z={result['err_z']:.6f} | "
            f"time={result['time']:.2f}s"
        )

    y0_values = [item["y0"] for item in run_details]
    z0_values = [item["z0"] for item in run_details]
    errors_y = [item["err_y"] for item in run_details]
    errors_z = [item["err_z"] for item in run_details]
    cpu_times = [item["time"] for item in run_details]

    stats = {
        "base_seed": base_seed,
        "K": K,
        "y0_values": y0_values,
        "z0_values": z0_values,
        "errors_y": errors_y,
        "errors_z": errors_z,
        "cpu_times": cpu_times,
        "max_err_y": float(np.max(errors_y)),
        "min_err_y": float(np.min(errors_y)),
        "avg_err_y": float(np.mean(errors_y)),
        "std_err_y": float(np.std(errors_y)),
        "rel_l1_err_y": float(np.mean(errors_y) / abs(true_y0)),
        "max_err_z": float(np.max(errors_z)),
        "min_err_z": float(np.min(errors_z)),
        "avg_err_z": float(np.mean(errors_z)),
        "std_err_z": float(np.std(errors_z)),
        "rel_l1_err_z": float(np.mean(errors_z) / abs(true_z0)),
        "avg_cpu": float(np.mean(cpu_times)),
        "run_details": run_details
    }
    return stats


# =========================================================
# 保存函数
# =========================================================
def save_summary_csv(summary_list, filepath):
    with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "base_seed", "K",
            "max_err_y", "min_err_y", "avg_err_y", "std_err_y", "rel_l1_err_y",
            "max_err_z", "min_err_z", "avg_err_z", "std_err_z", "rel_l1_err_z",
            "avg_cpu"
        ])
        for s in summary_list:
            writer.writerow([
                s["base_seed"], s["K"],
                f"{s['max_err_y']:.10f}",
                f"{s['min_err_y']:.10f}",
                f"{s['avg_err_y']:.10f}",
                f"{s['std_err_y']:.10f}",
                f"{s['rel_l1_err_y']:.10f}",
                f"{s['max_err_z']:.10f}",
                f"{s['min_err_z']:.10f}",
                f"{s['avg_err_z']:.10f}",
                f"{s['std_err_z']:.10f}",
                f"{s['rel_l1_err_z']:.10f}",
                f"{s['avg_cpu']:.10f}",
            ])


def save_best_runs_csv(best_stats, filepath):
    with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "base_seed", "K", "run_idx", "seed", "y0", "z0", "err_y", "err_z", "time"
        ])
        for idx, item in enumerate(best_stats["run_details"], 1):
            writer.writerow([
                best_stats["base_seed"],
                best_stats["K"],
                idx,
                item["seed"],
                f"{item['y0']:.10f}",
                f"{item['z0']:.10f}",
                f"{item['err_y']:.10f}",
                f"{item['err_z']:.10f}",
                f"{item['time']:.10f}",
            ])


def save_best_meta_json(best_stats, filepath):
    meta = {
        "base_seed": best_stats["base_seed"],
        "K": best_stats["K"],
        "avg_err_y": best_stats["avg_err_y"],
        "std_err_y": best_stats["std_err_y"],
        "avg_err_z": best_stats["avg_err_z"],
        "std_err_z": best_stats["std_err_z"],
        "y0_values": best_stats["y0_values"],
        "z0_values": best_stats["z0_values"],
        "errors_y": best_stats["errors_y"],
        "errors_z": best_stats["errors_z"],
        "cpu_times": best_stats["cpu_times"],
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


# =========================================================
# 普通运行主程序：只跑一个 base_seed，不再搜索
# =========================================================
def run_fixed_base_seed():
    print("\n" + "=" * 72)
    print("开始运行固定 base_seed（第二篇例子，K=4）")
    print(f"base_seed = {BASE_SEED}")
    print(f"内部运行次数 = {runs}")
    print("=" * 72)

    total_start = time.time()

    stats = evaluate_base_seed(base_seed=BASE_SEED, print_diag=PRINT_DIAG)

    total_time = time.time() - total_start

    summary_csv_path = os.path.join(OUTPUT_DIR, "seed_search_results_example2_k4.csv")
    best_runs_csv_path = os.path.join(OUTPUT_DIR, "best_seed_runs.csv")
    best_meta_json_path = os.path.join(OUTPUT_DIR, "best_seed_meta.json")

    save_summary_csv([stats], summary_csv_path)
    save_best_runs_csv(stats, best_runs_csv_path)
    save_best_meta_json(stats, best_meta_json_path)

    print("\n" + "=" * 72)
    print("运行完成")
    print("=" * 72)
    print(f"总耗时: {total_time:.2f} 秒")
    print(f"base_seed          : {stats['base_seed']}")
    print(f"Avg. err (Y)       : {stats['avg_err_y']:.6f}")
    print(f"Std. err (Y)       : {stats['std_err_y']:.6f}")
    print(f"Avg. err (Z)       : {stats['avg_err_z']:.6f}")
    print(f"Std. err (Z)       : {stats['std_err_z']:.6f}")
    print(f"Avg CPU/run        : {stats['avg_cpu']:.4f}s")
    print("-" * 72)
    print("10 次结果：")
    for idx, item in enumerate(stats["run_details"], 1):
        print(
            f"  [Run {idx:02d}] Seed={item['seed']} | "
            f"Y0={item['y0']:.6f} | Z0={item['z0']:.6f} | "
            f"err_y={item['err_y']:.6f} | err_z={item['err_z']:.6f} | "
            f"time={item['time']:.2f}s"
        )
    print("-" * 72)
    print(f"已保存汇总: {summary_csv_path}")
    print(f"已保存10次结果: {best_runs_csv_path}")
    print(f"已保存元信息: {best_meta_json_path}")
    print("=" * 72)

    return stats


# =========================================================
# 主程序
# =========================================================
print("=" * 72)
print("第二篇例子 | 固定 base_seed 运行脚本 | K=4")
print(f"d={d}, T={T}, N={N}, samples={n_samples}, x0={x0}")
print(f"true_y0={true_y0:.6f}, true_z0={true_z0:.6f}")
print("=" * 72)

stats = run_fixed_base_seed()