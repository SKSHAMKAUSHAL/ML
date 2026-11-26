"""Code Style & Syntax Verification Script.

Verifies that all Python modules in src/, tests/, and root compile cleanly
without syntax errors, indentation anomalies, or undefined module structures.
"""

import ast
import py_compile
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

def check_all_files():
    print("=" * 70)
    print("PYTHON CODE SYNTAX & STRUCTURAL INTEGRITY VERIFICATION")
    print("=" * 70)

    py_files = list(BASE_DIR.rglob("*.py"))
    # Exclude .venv
    py_files = [f for f in py_files if ".venv" not in f.parts]

    errors = 0
    for f in sorted(py_files):
        rel_path = f.relative_to(BASE_DIR)
        try:
            # 1. Byte compilation check
            py_compile.compile(str(f), doraise=True)
            # 2. AST parsing check
            with open(f, "r", encoding="utf-8") as source_file:
                ast.parse(source_file.read(), filename=str(f))
            print(f"✓ {str(rel_path):<50} OK")
        except Exception as e:
            print(f"✗ {str(rel_path):<50} FAILED: {e}")
            errors += 1

    print("=" * 70)
    if errors == 0:
        print(f"All {len(py_files)} Python source files passed syntax and AST checks cleanly!")
    else:
        print(f"{errors} file(s) failed syntax checks.")
    print("=" * 70)
    return errors

if __name__ == "__main__":
    sys.exit(check_all_files())
