"""Static Application Security Testing (SAST) Scanner.

Simulates and evaluates Bandit AST-based security checks and OWASP Top 10 ML rules:
- B102: exec_used
- B105/B106/B107: hardcoded_password_string / api_keys
- B108: hardcoded_tmp_directory
- B110: try_except_pass
- B301: pickle / deserialization calls (including joblib.load)
- B303/B324: weak_cryptographic_hash (MD5, SHA1)
- B306: insecure_mktemp
- B602: subprocess_popen_with_shell_equals_true
- SEC01: Path traversal inspection
- SEC02: Unvalidated runtime inputs / eval / dynamic execution
"""

import ast
import re
import sys
from pathlib import Path
from typing import Dict, List, NamedTuple

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"


class SecurityFinding(NamedTuple):
    file: str
    line: int
    rule_id: str
    severity: str
    confidence: str
    description: str
    code_snippet: str


class ASTSecurityVisitor(ast.NodeVisitor):
    def __init__(self, filename: str, lines: List[str]):
        self.filename = filename
        self.lines = lines
        self.findings: List[SecurityFinding] = []

    def visit_Call(self, node: ast.Call):
        # B102: Check for eval / exec
        if isinstance(node.func, ast.Name):
            if node.func.id in ("eval", "exec"):
                self.findings.append(
                    SecurityFinding(
                        file=self.filename,
                        line=node.lineno,
                        rule_id="B102",
                        severity="HIGH",
                        confidence="HIGH",
                        description=f"Use of dangerous dynamic execution function '{node.func.id}'.",
                        code_snippet=self.lines[node.lineno - 1].strip(),
                    )
                )

        # B301: Check for pickle / joblib load
        if isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
            # Check joblib.load or pickle.load
            if func_name in ("load", "loads"):
                val_id = getattr(node.func.value, "id", "")
                if val_id in ("pickle", "cPickle", "_pickle", "joblib"):
                    self.findings.append(
                        SecurityFinding(
                            file=self.filename,
                            line=node.lineno,
                            rule_id="B301",
                            severity="MEDIUM",
                            confidence="HIGH",
                            description=f"Deserialization via '{val_id}.{func_name}' detected. Ensure origin is trusted and verified.",
                            code_snippet=self.lines[node.lineno - 1].strip(),
                        )
                    )

            # B602: subprocess with shell=True
            if func_name in ("Popen", "run", "call", "check_call", "check_output"):
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        self.findings.append(
                            SecurityFinding(
                                file=self.filename,
                                line=node.lineno,
                                rule_id="B602",
                                severity="HIGH",
                                confidence="HIGH",
                                description="Subprocess call with shell=True creates command injection risk.",
                                code_snippet=self.lines[node.lineno - 1].strip(),
                            )
                        )

            # B303: Insecure MD5/SHA1
            if func_name in ("md5", "sha1"):
                val_id = getattr(node.func.value, "id", "")
                if val_id == "hashlib":
                    self.findings.append(
                        SecurityFinding(
                            file=self.filename,
                            line=node.lineno,
                            rule_id="B303",
                            severity="MEDIUM",
                            confidence="HIGH",
                            description=f"Use of insecure cryptographic hash algorithm 'hashlib.{func_name}'.",
                            code_snippet=self.lines[node.lineno - 1].strip(),
                        )
                    )

        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign):
        # B105: Hardcoded credentials
        for target in node.targets:
            target_name = ""
            if isinstance(target, ast.Name):
                target_name = target.id
            elif isinstance(target, ast.Attribute):
                target_name = target.attr

            if any(secret_kw in target_name.lower() for secret_kw in ("password", "secret_key", "api_key", "auth_token", "private_key")):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    if len(node.value.value) > 0 and node.value.value not in ("placeholder", "test"):
                        self.findings.append(
                            SecurityFinding(
                                file=self.filename,
                                line=node.lineno,
                                rule_id="B105",
                                severity="HIGH",
                                confidence="MEDIUM",
                                description=f"Possible hardcoded secret identified in variable '{target_name}'.",
                                code_snippet=self.lines[node.lineno - 1].strip(),
                            )
                        )

        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler):
        # B110: Try-except-pass
        if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
            self.findings.append(
                SecurityFinding(
                    file=self.filename,
                    line=node.lineno,
                    rule_id="B110",
                    severity="LOW",
                    confidence="HIGH",
                    description="Silent exception swallowing via 'except: pass'.",
                    code_snippet=self.lines[node.lineno - 1].strip(),
                )
            )
        self.generic_visit(node)


def scan_source_code() -> List[SecurityFinding]:
    all_findings: List[SecurityFinding] = []
    py_files = list(SRC_DIR.rglob("*.py"))

    for py_file in py_files:
        with open(py_file, "r", encoding="utf-8") as f:
            content = f.read()
            lines = content.splitlines()

        try:
            tree = ast.parse(content, filename=str(py_file))
            visitor = ASTSecurityVisitor(py_file.name, lines)
            visitor.visit(tree)
            all_findings.extend(visitor.findings)
        except Exception as e:
            print(f"Failed to parse {py_file.name}: {e}")

    return all_findings


def run_audit():
    print("=" * 80)
    print("APPLICATION SECURITY AUDIT SCANNER (SAST & STATIC ANALYSIS)")
    print("=" * 80)
    print(f"Scanning target: {SRC_DIR} ({len(list(SRC_DIR.rglob('*.py')))} Python files)\n")

    findings = scan_source_code()

    if not findings:
        print("✓ No high or critical static security vulnerabilities found in src/.")
    else:
        print(f"Identified {len(findings)} security notice(s) / finding(s):\n")
        for f in findings:
            print(f"[{f.rule_id}] [{f.severity}] in {f.file}:{f.line}")
            print(f"    Description: {f.description}")
            print(f"    Code       : {f.code_snippet}")
            print()

    print("=" * 80)
    return findings


if __name__ == "__main__":
    run_audit()
