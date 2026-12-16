from __future__ import annotations

import ast
import csv
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PLACEHOLDER = re.compile(
    r"\[(?:입력|출력|학번|내용|작성)\]|TODO|TBD|빈칸|작성\s*필요|XXXX",
    re.IGNORECASE,
)
SECRET_ASSIGNMENT = re.compile(
    r"""(?im)^\s*(?:api[_-]?key|secret[_-]?key|access[_-]?token)\s*=\s*['"][^'"]{4,}['"]"""
)
PRIVATE_HEADER_TERMS = ("이름", "학번", "연락처", "전화번호", "휴대폰", "주소", "email", "phone")
PHONE_VALUE = re.compile(r"(?<!\d)01[016789][ -]?\d{3,4}[ -]?\d{4}(?!\d)")
EMAIL_VALUE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")


def main() -> int:
    checks: list[tuple[str, bool]] = []
    readme_path = ROOT / "README.md"
    ai_log_path = ROOT / "AI_LOG.md"
    clean_path = ROOT / "data" / "clean.csv"
    train_log_path = ROOT / "results" / "train_log.txt"
    wrong_path = ROOT / "results" / "wrong_examples.csv"

    readme = readme_path.read_text(encoding="utf-8") if readme_path.is_file() else ""
    checks.append(
        (
            "README 문제 문장과 빈칸",
            "넣으면" in readme and not PLACEHOLDER.search(readme),
        )
    )

    clean_rows = 0
    if clean_path.is_file():
        with clean_path.open("r", encoding="utf-8-sig", newline="") as file:
            clean_rows = max(sum(1 for _ in csv.reader(file)) - 1, 0)
    checks.append(("정제 데이터 100행 이상", clean_path.is_file() and clean_rows >= 100))

    python_files = sorted(ROOT.rglob("*.py"))
    syntax_ok = bool(python_files)
    for path in python_files:
        if any(part in {".venv", "venv", "__pycache__"} for part in path.parts):
            continue
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (SyntaxError, UnicodeDecodeError):
            syntax_ok = False
    checks.append(("모든 Python 파일 문법", syntax_ok))

    newer_evidence = (
        train_log_path.is_file()
        and clean_path.is_file()
        and all(
            train_log_path.stat().st_mtime_ns > path.stat().st_mtime_ns
            for path in [ROOT / "train.py", ROOT / "clean.py", clean_path]
            if path.is_file()
        )
    )
    checks.append(("실행 로그가 코드·데이터보다 최신", newer_evidence))
    checks.append(("오분류 사례 파일", wrong_path.is_file()))

    text_files = [
        path
        for suffix in ("*.py", "*.md")
        for path in ROOT.rglob(suffix)
        if not any(part in {".venv", "venv", "__pycache__", "raw"} for part in path.parts)
    ]
    has_secret = any(
        SECRET_ASSIGNMENT.search(path.read_text(encoding="utf-8"))
        for path in text_files
    )
    checks.append(("코드·문서에 평문 비밀키 없음", not has_secret))

    privacy_ok = False
    if clean_path.is_file():
        with clean_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            headers = reader.fieldnames or []
            rows = list(reader)
        private_headers = any(
            term.casefold() in header.casefold()
            for header in headers
            for term in PRIVATE_HEADER_TERMS
        )
        private_values = any(
            PHONE_VALUE.search(value) or EMAIL_VALUE.search(value)
            for row in rows
            for value in row.values()
            if value
        )
        privacy_ok = not private_headers and not private_values
    checks.append(("정제 데이터 개인정보 형태 없음", privacy_ok))

    ai_log = ai_log_path.read_text(encoding="utf-8") if ai_log_path.is_file() else ""
    checks.append(("AI_LOG 빈칸 없음", bool(ai_log) and not PLACEHOLDER.search(ai_log)))

    lines = [
        f"{'PASS' if passed else 'FAIL'} {index}. {name}"
        for index, (name, passed) in enumerate(checks, start=1)
    ]
    failures = sum(not passed for _, passed in checks)
    lines.append(f"FAIL {failures}개")
    output = "\n".join(lines)
    print(output)

    if len(sys.argv) > 1:
        output_path = Path(sys.argv[1])
        if not output_path.is_absolute():
            output_path = ROOT / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output + "\n", encoding="utf-8")
        print(f"점검 결과 저장: {output_path}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
