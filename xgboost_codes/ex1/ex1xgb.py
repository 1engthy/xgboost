import numpy as np
import xgboost as xgb
import math
import time

np.set_printoptions(precision=6, suppress=True)

# =========================================================
# Example 2 (PDF) 参数
# ln-domain version
# =========================================================
d = 50
T = 0.5
x0 = 100.0
a = 0.06
b = 0.2
R1 = 0.04
R2 = 0.06
K1 = 120.0
K2 = 150.0

N = 4
ht = T / N

n_samples = 10000
runs = 10
base_seed = 2025

# benchmark from paper
true_y0 = 17.9743

# ln-domain drift
mu_ln = a - 0.5 * b * b
x0_ln = math.log(x0)

# K = 1 单步格式
alphayiba = [1.0]
alpha = [0.5, 0.5]
beta = [1.0]

# =========================================================
# XGBoost 参数（保留你原来代码风格）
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
# Example 2 终端条件
# Y_T = max(max_k(X_T^k-K1),0) - 2 max(max_k(X_T^k-K2),0)
# 这里 X_T^k = exp(Xhat_T^k)
# =========================================================
def terminal_payoff(x_ln):
    """
    x_ln: shape = (n_samples, d)
    """
    s = np.exp(x_ln)
    max_s = np.max(s, axis=1)
    payoff = np.maximum(max_s - K1, 0.0) - 2.0 * np.maximum(max_s - K2, 0.0)
    return payoff


# =========================================================
# Driver in Example 2
# -dY_t = f(Y_t, Z_t) dt - Z_t dW_t
# f(y,z) = -R1 y - ((a-R1)/b) sum z_k + (R2-R1) max(sum z_k / b - y, 0)
# =========================================================
def fxg(y, z_sum):
    return (
        -R1 * y
        - ((a - R1) / b) * z_sum
        + (R2 - R1) * np.maximum(z_sum / b - y, 0.0)
    )


# =========================================================
# 单次运行
# =========================================================
def run_single(seed: int):
    start_time = time.time()
    rng = np.random.default_rng(seed)

    # -----------------------------------------------------
    # ln-domain 正向路径
    # dXhat = (a - 0.5 b^2) dt + b dW
    # -----------------------------------------------------
    dW = math.sqrt(ht) * rng.standard_normal((n_samples, N, d))
    X_ln = np.zeros((n_samples, N + 1, d), dtype=float)
    X_ln[:, 0, :] = x0_ln

    for i in range(1, N + 1):
        X_ln[:, i, :] = X_ln[:, i - 1, :] + mu_ln * ht + b * dW[:, i - 1, :]

    # -----------------------------------------------------
    # 初始化 Y, Zsum
    # 这里只回归 sum(Z_k)，因为 driver 只依赖 sum(Z_k)
    # -----------------------------------------------------
    Y_pi = np.zeros((n_samples, N + 1), dtype=float)
    Zsum_pi = np.zeros((n_samples, N + 1), dtype=float)

    # 终端条件
    Y_pi[:, N] = terminal_payoff(X_ln[:, N, :])

    y0_pred = None
    zsum0_pred = None

    # -----------------------------------------------------
    # backward recursion: i = N-1, ..., 1
    # -----------------------------------------------------
    for i in range(N - 1, 0, -1):
        X_feat = X_ln[:, i, :].astype(float)

        # Step A: 预测 Ybar_i
        f_next = fxg(Y_pi[:, i + 1], Zsum_pi[:, i + 1])
        y_bar_target = Y_pi[:, i + 1] + alphayiba[0] * ht * f_next

        model_ybar = make_model(seed + 1000 + i)
        model_ybar.fit(X_feat, y_bar_target)
        y_bar_pred = model_ybar.predict(X_feat)

        # Step B: 预测 Zsum_i
        # Zsum_i ≈ E_i[Y_{i+1} * sum(dW_i)] / h
        dW_sum_i = np.sum(dW[:, i, :], axis=1)
        zsum_target = beta[0] * Y_pi[:, i + 1] * dW_sum_i / ht

        model_z = make_model(seed + 2000 + i)
        model_z.fit(X_feat, zsum_target)
        zsum_pred = model_z.predict(X_feat)
        Zsum_pi[:, i] = zsum_pred

        # Step C: 更新 Y_i
        f_curr = fxg(y_bar_pred, Zsum_pi[:, i])
        y_target = (
            Y_pi[:, i + 1]
            + alpha[0] * ht * f_curr
            + alpha[1] * ht * f_next
        )

        model_y = make_model(seed + 3000 + i)
        model_y.fit(X_feat, y_target)
        Y_pi[:, i] = model_y.predict(X_feat)

        # 在 i=1 时，对 x0_ln * 1_d 做预测
        if i == 1:
            x_init = np.full((1, d), x0_ln, dtype=float)
            y0_pred = float(model_y.predict(x_init)[0])
            zsum0_pred = float(model_z.predict(x_init)[0])

    # -----------------------------------------------------
    # 最后一步：i = 0
    # X0 为常数，也可以直接用样本均值近似条件期望
    # 这里保留你代码风格，最终输出仍采用 i=1 时对 x0 的预测
    # -----------------------------------------------------
    err_y = abs(y0_pred - true_y0)
    run_time = time.time() - start_time

    return {
        "seed": seed,
        "y0": float(y0_pred),
        "zsum0": float(zsum0_pred),
        "err_y": float(err_y),
        "time": float(run_time)
    }


# =========================================================
# 主程序：10 次运行
# =========================================================
run_details = []

print("=" * 72)
print("PDF Example 2 | XGBoost backward regression")
print(f"d={d}, T={T}, N={N}, samples={n_samples}")
print(f"x0={x0}, a={a}, b={b}, R1={R1}, R2={R2}, K1={K1}, K2={K2}")
print(f"benchmark Y0 = {true_y0:.6f}")
print("=" * 72)

for k in range(runs):
    seed = base_seed + k
    result = run_single(seed)
    run_details.append(result)

    print(
        f"[Run {k + 1:02d}/{runs}] "
        f"Seed={result['seed']} | "
        f"Y0={result['y0']:.6f} | "
        f"Zsum0={result['zsum0']:.6f} | "
        f"err_y={result['err_y']:.6f} | "
        f"time={result['time']:.2f}s"
    )

# =========================================================
# 统计结果
# =========================================================
y0_values = [item["y0"] for item in run_details]
zsum0_values = [item["zsum0"] for item in run_details]
errors_y = [item["err_y"] for item in run_details]
cpu_times = [item["time"] for item in run_details]

avg_err_y = np.mean(errors_y)
std_err_y = np.std(errors_y)
max_err_y = np.max(errors_y)
min_err_y = np.min(errors_y)
rel_l1_err_y = avg_err_y / abs(true_y0)

print("\n" + "=" * 72)
print("统计结果")
print("=" * 72)
print("各次 Y0 / Zsum0 结果：")
for idx, item in enumerate(run_details, 1):
    print(
        f"  [Run {idx:02d}] Seed={item['seed']} | "
        f"Y0={item['y0']:.6f} | "
        f"Zsum0={item['zsum0']:.6f} | "
        f"err_y={item['err_y']:.6f}"
    )

print("-" * 72)
print(f"Ref. value Y0 : {true_y0:.6f}")
print(f"Max. err (Y0) : {max_err_y:.6f}")
print(f"Min. err (Y0) : {min_err_y:.6f}")
print(f"Avg. err (Y0) : {avg_err_y:.6f}")
print(f"Std. err (Y0) : {std_err_y:.6f}")
print(f"Rel L1-err Y0 : {rel_l1_err_y:.6f}")
print("-" * 72)
print(f"Avg CPU/run   : {np.mean(cpu_times):.4f}s")
print("=" * 72)