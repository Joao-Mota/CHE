import csv
import itertools
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_CSV = ROOT_DIR / "experiment_results_second.csv"
BIN_DIR = ROOT_DIR / "bin"
JACA_ROOT = ROOT_DIR.parents[2]

DATASETS = [
    {
        "name": "WISDM",
        "scenario": "wisdm",
        "scenario_features": 1,
        "num_features": 43,
        "train_path": str(JACA_ROOT / "sources" / "har-knn" / "scenario-wisdm" / "train2_norm.dat"),
        "test_path": str(JACA_ROOT / "sources" / "har-knn" / "scenario-wisdm" / "test2_notnorm.dat"),
    },
    {
        "name": "PAMAP2",
        "scenario": "pamap2",
        "scenario_features": 2,
        "num_features": 90,
        "train_path": str(JACA_ROOT / "sources" / "har-knn" / "scenario-pamap2" / "train2_norm.dat"),
        "test_path": str(JACA_ROOT / "sources" / "har-knn" / "scenario-pamap2" / "test2_notnorm.dat"),
    },
]

K_VALUES = [3, 5, 20]
DT_VALUES = [1]
SPECIALIZED_VALUES = [0, 1]  # SPECIALIZED=1 is meaningful only when K=3
MATH_TYPE_VALUES = [1]
USE_SQRT_VALUES = [1]
TOPK_IMPL_VALUES = [0, 1, 2]  # 0=baseline, 1=top-k insertion using dist_points[], 2=streaming top-k insertion (no dist_points[])
BASE_OPT_FLAGS = ["-O1", "-O3"]
ADDITIONAL_FLAGS = [""]
RUNS_PER_CONFIG = 10
# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def percentile(data: List[float], p: float) -> float:
    """Compute percentile p (0-100) with linear interpolation."""
    if not data:
        raise ValueError("No data for percentile")
    if not (0 <= p <= 100):
        raise ValueError("Percentile must be in [0, 100]")
    xs = sorted(data)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    if f == c:
        return xs[f]
    d0 = xs[f] * (c - k)
    d1 = xs[c] * (k - f)
    return d0 + d1


def compute_iqr(values: List[float]) -> float:
    q1 = percentile(values, 25.0)
    q3 = percentile(values, 75.0)
    return q3 - q1


def ensure_results_csv() -> None:
    header = [
        "Dataset",
        "K",
        "DT",
        "Specialized",
        "Math_Type",
        "Sqrt",
        "TopK_Impl",
        "Compiler_Flags",
        "Median_Time_s",
        "IQR",
        "Accuracy",
    ]
    if not RESULTS_CSV.exists():
        with RESULTS_CSV.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)


def append_result_row(row: Dict[str, object]) -> None:
    ensure_results_csv()
    with RESULTS_CSV.open("a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                row["Dataset"],
                row["K"],
                row["DT"],
                row["Specialized"],
                row["Math_Type"],
                row["Sqrt"],
                row["TopK_Impl"],
                row["Compiler_Flags"],
                f"{row['Median_Time_s']:.6f}" if row["Median_Time_s"] is not None else "",
                f"{row['IQR']:.6f}" if row["IQR"] is not None else "",
                f"{row['Accuracy']:.4f}" if row["Accuracy"] is not None else "",
            ]
        )


def load_completed_configs() -> set:
    """Return a set of configuration keys already present in the CSV.

    Key format: (Dataset, K, DT, Specialized, Math_Type, Sqrt, TopK_Impl, Compiler_Flags)
    """
    completed = set()
    if not RESULTS_CSV.exists():
        return completed

    with RESULTS_CSV.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                key = (
                    row["Dataset"],
                    int(row["K"]),
                    int(row["DT"]),
                    int(row["Specialized"]),
                    int(row["Math_Type"]),
                    int(row["Sqrt"]),
                    int(row.get("TopK_Impl", 0)),
                    row["Compiler_Flags"],
                )
            except (KeyError, ValueError):
                continue
            completed.add(key)
    return completed


def get_binary_path() -> Path:
    """Return path to the compiled binary produced by the Makefile."""
    exe_name = "harknn.exe" if sys.platform.startswith("win") else "harknn"
    return BIN_DIR / exe_name


def build_compiler_flag_sets() -> List[str]:
    """Return list of compiler flag combinations to explore."""
    all_flags: List[str] = []
    for base in BASE_OPT_FLAGS:
        # baseline: base only
        all_flags.append(base)
        # combinations with additional flags (skip empty to avoid duplicates)
        for extra in ADDITIONAL_FLAGS:
            if not extra:
                continue
            all_flags.append(f"{base} {extra}")
    return all_flags


def macro_define(name: str, value: Optional[str]) -> str:
    """Return a -D style macro definition."""
    if value is None:
        return f"-D{name}"
    return f"-D{name}={value}"


def string_macro_define(name: str, value: str) -> str:
    """Return a -D macro for string literals, properly quoted."""
    # We want: -DNAME="value"
    return f'-D{name}=\\"{value}\\"'


def compile_binary(
    dataset: Dict[str, object],
    k: int,
    dt: int,
    specialized: int,
    math_type: int,
    use_sqrt: int,
    topk_impl: int,
    compiler_flags: str,
) -> None:
    """Compile the C code with the given configuration using the Makefile."""

    # Ensure JBSPATH points to the JACABenchSuite root (where "sources" lives),
    # as required by the project documentation. If the user has already set it,
    # we keep their value.
    env = os.environ.copy()
    env.setdefault("JBSPATH", str(ROOT_DIR.parents[2]))

    # Clean previous objects/binaries.
    clean_cmd = ["make", "cleanall"]
    subprocess.run(
        clean_cmd,
        cwd=ROOT_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    # Build with overridden variables for this configuration.
    make_cmd = [
        "make",
        "comp",
        f"SCENARIO={dataset['scenario']}",
        f"K={k}",
        f"DT={dt}",
        f"SPECIALIZED={specialized}",
        f"USE_SQRT={use_sqrt}",
        f"MATH_TYPE={math_type}",
        # Override paths to avoid Makefile defaults (e.g., train2_norm.dat) that may not exist.
        f"TRAIN_PATH={dataset['train_path']}",
        f"TEST_PATH={dataset['test_path']}",
        "READ=4",
        # Inject TOPK_IMPL as a preprocessor define via OPT
        f"OPT={compiler_flags} -DTOPK_IMPL={topk_impl}",
    ]

    result = subprocess.run(
        make_cmd,
        cwd=ROOT_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        print("  Compilation failed!")
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError("Compilation failed")


def maybe_wrap_with_perf(cmd: List[str]) -> List[str]:
    """Optionally wrap execution with perf stat on Linux, if requested.

    This is fail-safe: if perf is not available, we just return the original cmd.
    """
    if not sys.platform.startswith("linux"):
        return cmd

    use_perf = os.environ.get("USE_PERF", "0") == "1"
    if not use_perf:
        return cmd

    perf_cmd = [
        "perf",
        "stat",
        # These events may or may not exist on a given machine; errors are ignored.
        "-e",
        "power/energy-pkg/,power/energy-ram/",
        "--",
    ] + cmd
    return perf_cmd


def parse_run_output(output: str) -> Tuple[Optional[float], Optional[float]]:
    """Parse stdout from a single run to extract (time_s, accuracy_percent)."""
    time_s: Optional[float] = None
    acc: Optional[float] = None

    # Total execution time
    for line in output.splitlines():
        line = line.strip()
        if "Total execution time:" in line:
            # Example: "Total execution time:  0.1234 s"
            try:
                parts = line.split("Total execution time:")[-1].strip().split()
                if parts:
                    time_s = float(parts[0])
            except Exception:
                pass
        elif "kNN: accuracy =" in line:
            # Example: "kNN: accuracy = 97.50 %"
            try:
                # split by '=' and then by space
                rhs = line.split("=", 1)[1].strip()
                # rhs like "97.50 %"
                val_str = rhs.split()[0]
                acc = float(val_str)
            except Exception:
                pass

    return time_s, acc


def run_single_configuration(
    dataset: Dict[str, object],
    k: int,
    dt: int,
    specialized: int,
    math_type: int,
    use_sqrt: int,
    topk_impl: int,
    compiler_flags: str,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Compile and execute a single configuration, returning (median_time, iqr, accuracy)."""
    binary_path = get_binary_path()

    compile_binary(
        dataset=dataset,
        k=k,
        dt=dt,
        specialized=specialized,
        math_type=math_type,
        use_sqrt=use_sqrt,
        topk_impl=topk_impl,
        compiler_flags=compiler_flags,
    )

    times: List[float] = []
    accs: List[float] = []

    for run_idx in range(1, RUNS_PER_CONFIG + 1):
        cmd = [str(binary_path)]
        cmd = maybe_wrap_with_perf(cmd)

        result = subprocess.run(
            cmd,
            cwd=ROOT_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode != 0:
            print("    Execution failed (non-zero return code)")
            print(result.stdout)
            print(result.stderr)
            # Do not raise immediately: record as failed configuration
            break

        time_s, acc = parse_run_output(result.stdout)
        if time_s is not None:
            times.append(time_s)
        if acc is not None:
            accs.append(acc)

    # Clean up binary after runs
    if not times:
        print("  Warning: no valid timing information collected.")
        return None, None, None

    median_time = statistics.median(times)
    iqr = compute_iqr(times)
    accuracy = statistics.mean(accs) if accs else None

    return median_time, iqr, accuracy


def generate_configurations():
    """Yield all valid experiment configurations."""
    compiler_flag_sets = build_compiler_flag_sets()

    for dataset in DATASETS:
        for k, dt, specialized, math_type, use_sqrt, topk_impl in itertools.product(
            K_VALUES, DT_VALUES, SPECIALIZED_VALUES, MATH_TYPE_VALUES, USE_SQRT_VALUES, TOPK_IMPL_VALUES
        ):
            # Constraint: SPECIALIZED == 1 is only valid when K == 3
            if specialized == 1 and k != 3:
                continue

            for flags in compiler_flag_sets:
                yield dataset, k, dt, specialized, math_type, use_sqrt, topk_impl, flags


def main() -> None:
    ensure_results_csv()
    completed = load_completed_configs()

    all_configs = list(generate_configurations())
    total = len(all_configs)

    # Count how many are new (not yet in CSV)
    pending_indices = []
    for idx, (dataset, k, dt, specialized, math_type, use_sqrt, topk_impl, flags) in enumerate(
        all_configs, start=1
    ):
        key = (
            dataset["name"],
            k,
            dt,
            specialized,
            math_type,
		    use_sqrt,
		    topk_impl,
            flags,
        )
        if key not in completed:
            pending_indices.append(idx)

    print(f"Total configurations in grid: {total}")
    print(f"Already completed (found in CSV): {total - len(pending_indices)}")
    print(f"Remaining to run this session: {len(pending_indices)}")

    if not pending_indices:
        print("Nothing to do: all configurations already present in CSV.")
        return

    for idx, (dataset, k, dt, specialized, math_type, use_sqrt, topk_impl, flags) in zip(
        pending_indices,
        [all_configs[i - 1] for i in pending_indices],
    ):
        print(
            f"[{idx}/{total}] Dataset={dataset['name']}, "
            f"K={k}, DT={dt}, SPEC={specialized}, "
            f"MATH_TYPE={math_type}, USE_SQRT={use_sqrt}, "
            f"TOPK_IMPL={topk_impl}, FLAGS='{flags}'"
        )

        try:
            median_time, iqr, accuracy = run_single_configuration(
                dataset=dataset,
                k=k,
                dt=dt,
                specialized=specialized,
                math_type=math_type,
                use_sqrt=use_sqrt,
                topk_impl=topk_impl,
                compiler_flags=flags,
            )
        except RuntimeError:
            # Compilation or execution failed – record empty metrics
            median_time = None
            iqr = None
            accuracy = None

        row = {
            "Dataset": dataset["name"],
            "K": k,
            "DT": dt,
            "Specialized": specialized,
            "Math_Type": math_type,
            "Sqrt": use_sqrt,
            "TopK_Impl": topk_impl,
            "Compiler_Flags": flags,
            "Median_Time_s": median_time,
            "IQR": iqr,
            "Accuracy": accuracy,
        }
        append_result_row(row)

    print("All experiments finished. Results saved to", RESULTS_CSV)


if __name__ == "__main__":
    main()


