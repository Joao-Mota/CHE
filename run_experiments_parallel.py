import csv
import itertools
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_CSV = ROOT_DIR / "experiment_results_parallel.csv"
BIN_DIR = ROOT_DIR / "bin"

DATASETS = [
    {
        "name": "WISDM",
        "scenario": "wisdm",
        "scenario_features": 1,
        "num_features": 43,
        "train_path": "../scenario-wisdm/train2_norm.dat",
        "test_path": "../scenario-wisdm/test2_notnorm.dat",
    },
    {
        "name": "PAMAP2",
        "scenario": "pamap2",
        "scenario_features": 2,
        "num_features": 90,
        "train_path": "../scenario-pamap2/train2_norm.dat",
        "test_path": "../scenario-pamap2/test2_notnorm.dat",
    },
]

K_VALUES = [3]
DT_VALUES = [1] 
SPECIALIZED_VALUES = [1]
MATH_TYPE_VALUES = [1]
USE_SQRT_VALUES = [1]
TOPK_IMPL_VALUES = [0, 2]  # 0: baseline, 2: streaming
NUM_THREADS_VALUES = list(range(1, os.cpu_count() + 1))
OPT_FLAGS = ["-O2"]  # fixed for parallel experiments
RUNS_PER_CONFIG = 10  # match original experiments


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
        "Topk_Impl",
        "Num_Threads",
        "Compiler_Flags",
        "Median_Time_s",
        "IQR",
        "Accuracy",
        "Median_Energy_J",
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
                row["Topk_Impl"],
                row["Num_Threads"],
                row["Compiler_Flags"],
                row["Median_Time_s"],
                row["IQR"],
                row["Accuracy"],
                row["Median_Energy_J"],
            ]
        )


def get_binary_path() -> Path:
    """Return the path to the compiled binary."""
    return BIN_DIR / "harknn"


def compile_binary(
    dataset: Dict[str, object],
    k: int,
    dt: int,
    specialized: int,
    math_type: int,
    use_sqrt: int,
    topk_impl: int,
    num_threads: int,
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
        "READ=4",
        f"OPT={compiler_flags}",
        f"MATH_TYPE={math_type}",
        f"TOPK_IMPL={topk_impl}",
        f"NUM_THREADS={num_threads}",
        "OUTPUT=0",  # disable output for performance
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
    """Wrap execution with perf stat for energy measurement on Linux, if available."""
    if not sys.platform.startswith("linux"):
        return cmd

    # Check if perf is available and power events are supported
    try:
        subprocess.run(["perf", "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        # Check if power events are available
        result = subprocess.run(["perf", "list"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if "power/energy-cores" not in result.stdout and "power/energy-pkg" not in result.stdout:
            return cmd  # power events not available
    except (subprocess.CalledProcessError, FileNotFoundError):
        return cmd  # perf not available

    perf_cmd = [
        "perf",
        "stat",
        "-e",
        "power/energy-cores/,power/energy-pkg/",
        "--",
    ] + cmd
    return perf_cmd


def parse_run_output(stdout: str, stderr: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Parse stdout and stderr from a run to extract (time_s, accuracy_percent, energy_J)."""
    time_s: Optional[float] = None
    acc: Optional[float] = None
    energy: Optional[float] = None

    # Total execution time from stdout
    for line in stdout.splitlines():
        line = line.strip()
        if "Total execution time:" in line:
            try:
                parts = line.split("Total execution time:")[-1].strip().split()
                if parts:
                    time_s = float(parts[0])
            except Exception:
                pass
        elif "kNN: accuracy =" in line:
            try:
                rhs = line.split("=", 1)[1].strip()
                val_str = rhs.split()[0]
                acc = float(val_str)
            except Exception:
                pass

    # Energy from perf stderr
    for line in stderr.splitlines():
        line = line.strip()
        if "power/energy-cores/" in line or "power/energy-pkg/" in line:
            try:
                parts = line.split()
                for part in parts:
                    if "Joules" in part:
                        # Find the number before Joules
                        idx = parts.index(part) - 1
                        if idx >= 0:
                            energy = float(parts[idx])
                            break
            except Exception:
                pass

    return time_s, acc, energy


def run_single_configuration(
    dataset: Dict[str, object],
    k: int,
    dt: int,
    specialized: int,
    math_type: int,
    use_sqrt: int,
    topk_impl: int,
    num_threads: int,
    compiler_flags: str,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Compile and execute a single configuration, returning (median_time, iqr, acc, median_energy)."""
    binary_path = get_binary_path()

    compile_binary(
        dataset=dataset,
        k=k,
        dt=dt,
        specialized=specialized,
        math_type=math_type,
        use_sqrt=use_sqrt,
        topk_impl=topk_impl,
        num_threads=num_threads,
        compiler_flags=compiler_flags,
    )

    times: List[float] = []
    accs: List[float] = []
    energies: List[float] = []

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
            break

        time_s, acc, energy = parse_run_output(result.stdout, result.stderr)
        if time_s is not None:
            times.append(time_s)
        if acc is not None:
            accs.append(acc)
        if energy is not None:
            energies.append(energy)

    if not times:
        print("  Warning: no valid timing information collected.")
        return None, None, None, None

    median_time = statistics.median(times)
    iqr = compute_iqr(times)
    accuracy = statistics.mean(accs) if accs else None
    median_energy = statistics.median(energies) if energies else None

    return median_time, iqr, accuracy, median_energy


def main() -> None:
    """Run all parallel experiments."""
    print(f"Running parallel experiments on {os.cpu_count()} cores...")

    for dataset in DATASETS:
        print(f"Dataset: {dataset['name']}")
        for topk_impl, num_threads in itertools.product(TOPK_IMPL_VALUES, NUM_THREADS_VALUES):
            print(f"  Topk_Impl: {topk_impl}, Num_Threads: {num_threads}")
            for k, dt, specialized, math_type, use_sqrt, compiler_flags in itertools.product(
                K_VALUES, DT_VALUES, SPECIALIZED_VALUES, MATH_TYPE_VALUES, USE_SQRT_VALUES, OPT_FLAGS
            ):
                median_time, iqr, accuracy, median_energy = run_single_configuration(
                    dataset=dataset,
                    k=k,
                    dt=dt,
                    specialized=specialized,
                    math_type=math_type,
                    use_sqrt=use_sqrt,
                    topk_impl=topk_impl,
                    num_threads=num_threads,
                    compiler_flags=compiler_flags,
                )
                if median_time is not None:
                    row = {
                        "Dataset": dataset["name"],
                        "K": k,
                        "DT": dt,
                        "Specialized": specialized,
                        "Math_Type": math_type,
                        "Sqrt": use_sqrt,
                        "Topk_Impl": topk_impl,
                        "Num_Threads": num_threads,
                        "Compiler_Flags": compiler_flags,
                        "Median_Time_s": f"{median_time:.6f}",
                        "IQR": f"{iqr:.6f}",
                        "Accuracy": f"{accuracy:.2f}" if accuracy else "N/A",
                        "Median_Energy_J": f"{median_energy:.3f}" if median_energy else "N/A",
                    }
                    append_result_row(row)
                    print(f"    Time: {median_time:.4f}s, Energy: {median_energy:.3f}J" if median_energy else f"    Time: {median_time:.4f}s")


if __name__ == "__main__":
    main()
