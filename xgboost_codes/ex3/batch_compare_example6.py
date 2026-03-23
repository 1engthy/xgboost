import os
import csv
import json
import traceback

from xgb_example6_fixed import run_xgb_experiment
from dbdp1_example6_fixed import run_dbdp1_experiment

# =========================================================
# 批量对比配置
# =========================================================
D_LIST = [1, 2, 5, 8, 10 ]
T = 1.0
N = 120
N_SAMPLES = 20000
SEED_LIST = list(range(2025, 2035))

OUTPUT_DIR = "batch_compare_example6"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================================================
# 可选：按不同 d 设置不同训练参数
# 你可以先都用默认值；后面再细调
# =========================================================
def get_xgb_kwargs(d):
    return dict(
        d=d,
        T=T,
        n_samples=N_SAMPLES,
        N=N,
        seed_list=SEED_LIST,
        save=True,
    )


def get_dbdp1_kwargs(d):
    return dict(
        d=d,
        T=T,
        n_samples=N_SAMPLES,
        N=N,
        seed_list=SEED_LIST,
        save=True,
    )

# =========================================================
# 汇总字段
# =========================================================
def flatten_stats(stats):
    return {
        "method": stats.get("method", ""),
        "d": stats.get("d", None),
        "T": stats.get("T", None),
        "N": stats.get("N", None),
        "n_samples": stats.get("n_samples", None),
        "runs": stats.get("runs", None),

        "max_err_y": stats.get("max_err_y", None),
        "min_err_y": stats.get("min_err_y", None),
        "avg_err_y": stats.get("avg_err_y", None),
        "std_err_y": stats.get("std_err_y", None),
        "rel_l1_err_y": stats.get("rel_l1_err_y", None),

        "max_err_z": stats.get("max_err_z", None),
        "min_err_z": stats.get("min_err_z", None),
        "avg_err_z": stats.get("avg_err_z", None),
        "std_err_z": stats.get("std_err_z", None),
        "rel_l1_err_z": stats.get("rel_l1_err_z", None),

        "avg_cpu": stats.get("avg_cpu", None),
        "total_time": stats.get("total_time", None),
        "status": stats.get("status", "ok"),
        "error_message": stats.get("error_message", ""),
    }


# =========================================================
# 保存 CSV
# =========================================================
def save_csv(records, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "method", "d", "T", "N", "n_samples", "runs",
            "max_err_y", "min_err_y", "avg_err_y", "std_err_y", "rel_l1_err_y",
            "max_err_z", "min_err_z", "avg_err_z", "std_err_z", "rel_l1_err_z",
            "avg_cpu", "total_time", "status", "error_message"
        ])

        for r in records:
            writer.writerow([
                r["method"],
                r["d"],
                r["T"],
                r["N"],
                r["n_samples"],
                r["runs"],
                f"{r['max_err_y']:.10f}" if r["max_err_y"] is not None else "",
                f"{r['min_err_y']:.10f}" if r["min_err_y"] is not None else "",
                f"{r['avg_err_y']:.10f}" if r["avg_err_y"] is not None else "",
                f"{r['std_err_y']:.10f}" if r["std_err_y"] is not None else "",
                f"{r['rel_l1_err_y']:.10f}" if r["rel_l1_err_y"] is not None else "",
                f"{r['max_err_z']:.10f}" if r["max_err_z"] is not None else "",
                f"{r['min_err_z']:.10f}" if r["min_err_z"] is not None else "",
                f"{r['avg_err_z']:.10f}" if r["avg_err_z"] is not None else "",
                f"{r['std_err_z']:.10f}" if r["std_err_z"] is not None else "",
                f"{r['rel_l1_err_z']:.10f}" if r["rel_l1_err_z"] is not None else "",
                f"{r['avg_cpu']:.10f}" if r["avg_cpu"] is not None else "",
                f"{r['total_time']:.10f}" if r["total_time"] is not None else "",
                r["status"],
                r["error_message"],
            ])


# =========================================================
# 保存 JSON
# =========================================================
def save_json(records, path):
    payload = {
        "setting": {
            "D_LIST": D_LIST,
            "T": T,
            "N": N,
            "N_SAMPLES": N_SAMPLES,
            "SEED_LIST": SEED_LIST,
        },
        "results": records
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)


# =========================================================
# 打印简表
# =========================================================
def print_summary(records):
    print("\n" + "=" * 96)
    print("批量对比结果汇总")
    print("=" * 96)

    for d in D_LIST:
        sub = [r for r in records if r["d"] == d]
        print(f"\nd = {d}")
        print("-" * 96)
        for r in sub:
            if r["status"] != "ok":
                print(f"[{r['method']}] FAILED | {r['error_message']}")
                continue

            print(
                f"[{r['method']}] "
                f"Avg.err(Y)={r['avg_err_y']:.6f} ± {r['std_err_y']:.6f} | "
                f"Rel.err(Y)={r['rel_l1_err_y']:.6%} | "
                f"Avg.err(Z)={r['avg_err_z']:.6f} ± {r['std_err_z']:.6f} | "
                f"Rel.err(Z)={r['rel_l1_err_z']:.6%} | "
                f"Avg CPU={r['avg_cpu']:.4f}s"
            )

    print("\n" + "=" * 96)


# =========================================================
# 单个方法安全运行
# =========================================================
def safe_run(method_name, fn, kwargs):
    try:
        stats = fn(**kwargs)
        stats["status"] = "ok"
        stats["error_message"] = ""
        return flatten_stats(stats)
    except Exception as e:
        traceback.print_exc()
        return {
            "method": method_name,
            "d": kwargs.get("d"),
            "T": kwargs.get("T"),
            "N": kwargs.get("N"),
            "n_samples": kwargs.get("n_samples"),
            "runs": len(kwargs.get("seed_list", [])),
            "max_err_y": None,
            "min_err_y": None,
            "avg_err_y": None,
            "std_err_y": None,
            "rel_l1_err_y": None,
            "max_err_z": None,
            "min_err_z": None,
            "avg_err_z": None,
            "std_err_z": None,
            "rel_l1_err_z": None,
            "avg_cpu": None,
            "total_time": None,
            "status": "failed",
            "error_message": str(e),
        }


# =========================================================
# 主程序
# =========================================================
def main():
    all_records = []

    print("=" * 96)
    print("开始批量对比 Example 6 | XGB-K1 vs DBDP1")
    print(f"D_LIST    = {D_LIST}")
    print(f"T         = {T}")
    print(f"N         = {N}")
    print(f"N_SAMPLES = {N_SAMPLES}")
    print(f"SEED_LIST = {SEED_LIST}")
    print("=" * 96)

    for d in D_LIST:
        print("\n" + "#" * 96)
        print(f"开始运行 d = {d}")
        print("#" * 96)

        xgb_record = safe_run(
            method_name="XGB-K1",
            fn=run_xgb_experiment,
            kwargs=get_xgb_kwargs(d)
        )
        all_records.append(xgb_record)

        dbdp1_record = safe_run(
            method_name="DBDP1",
            fn=run_dbdp1_experiment,
            kwargs=get_dbdp1_kwargs(d)
        )
        all_records.append(dbdp1_record)

        print("\n当前 d 运行完成。")

    csv_path = os.path.join(OUTPUT_DIR, "compare_all_d.csv")
    json_path = os.path.join(OUTPUT_DIR, "compare_all_d.json")

    save_csv(all_records, csv_path)
    save_json(all_records, json_path)
    print_summary(all_records)

    print(f"[保存完成] CSV : {csv_path}")
    print(f"[保存完成] JSON: {json_path}")


if __name__ == "__main__":
    main()