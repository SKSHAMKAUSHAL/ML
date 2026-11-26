"""Coverage Measurement Script using Python's standard library trace module.

Used to calculate exact line coverage when third-party pytest-cov is not installed.
"""

import sys
import trace
from pathlib import Path

# Add src and tests to sys.path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))
sys.path.insert(0, str(BASE_DIR))

import pytest

# Initialize Tracer focusing on breast_cancer_classifier package
tracer = trace.Trace(
    count=1,
    trace=0,
    ignoredirs=[sys.prefix, sys.exec_prefix],
)


def run():
    # Run pytest inside trace context
    print("Tracing test suite execution...")
    tracer.runfunc(pytest.main, ["-q"])

    # Analyze results
    results = tracer.results()
    package_dir = (BASE_DIR / "src" / "breast_cancer_classifier").resolve()

    print("\n" + "=" * 75)
    print(f"{'Module Name':<35} {'Executed Lines':<15} {'Total Code Lines':<18} {'Coverage'}")
    print("=" * 75)

    total_executed = 0
    total_executable = 0

    for py_file in sorted(package_dir.glob("*.py")):
        if py_file.name == "__init__.py":
            continue

        with open(py_file, "r", encoding="utf-8") as f:
            code_lines = [
                idx + 1
                for idx, line in enumerate(f)
                if line.strip() and not line.strip().startswith("#") and not line.strip().startswith('"""')
            ]

        file_counts = {
            line_no: count
            for (filename, line_no), count in results.counts.items()
            if Path(filename).resolve() == py_file.resolve()
        }

        executed_lines = [l for l in code_lines if l in file_counts and file_counts[l] > 0]

        pct = (len(executed_lines) / len(code_lines) * 100) if code_lines else 100.0
        total_executed += len(executed_lines)
        total_executable += len(code_lines)

        print(f"{py_file.name:<35} {len(executed_lines):<15} {len(code_lines):<18} {pct:.1f}%")

    total_pct = (total_executed / total_executable * 100) if total_executable else 100.0
    print("=" * 75)
    print(f"{'TOTAL':<35} {total_executed:<15} {total_executable:<18} {total_pct:.1f}%")
    print("=" * 75)


if __name__ == "__main__":
    run()
