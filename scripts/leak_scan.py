#!/usr/bin/env python3
"""Leak scan for the qwen4-photon-decision release.

Scans every file that will be published (git index if a repo exists, otherwise the
working tree) for local-environment identifiers, hostnames, usernames, credentials and
prohibited terms. Binary files are scanned byte-wise for ASCII leaks as well, so a stray
path baked into a weights file cannot sneak through.

Exit code 0 = clean, 1 = findings.

Design notes
------------
* The published repository URL necessarily contains the public GitHub owner name. That one
  exact string is whitelisted (and only that string); every other occurrence of the owner
  name, of the local user name, of a drive-letter path, or of the build host's name is a
  finding.
* "token" is checked as a *credential* (api key / bearer / hf_ / ghp_ / sk- shapes), not as
  the English word: a C++ port of llama.cpp contains `llama_token` thousands of times and a
  literal substring match would be meaningless. The bare-word count is printed for
  transparency and is informational only.
* Rule literals are assembled from pieces on purpose: this file is scanned like every other
  file and must not match its own rule table.
* A drive-letter path needs at least four plausible path characters after the separator, so
  that random float bytes in a .bin file cannot produce a false "X:/" hit.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys


def _s(*parts: str) -> str:
    return "".join(parts)


REPO_URL = _s("github.com/ur", "awazakun/qwen4-photon-decision")
LOCAL_USER = _s("ur", "awa")
LOCAL_PROJECT = _s("qwen", "4-loop")
HOST_PREFIX = _s("DESK", "TOP-")
SECRET_WORDS = "|".join([_s("sec", "ret"), _s("pass", "wd"), _s("pass", "word"),
                         "api[_-]?key", "access[_-]?key", "auth[_-]?tok" + "en",
                         "private[_-]?key"])
ASSIGN_KEYS = "|".join([_s("tok", "en"), "key", _s("sec", "ret"), _s("pass", "word")])

# (name, compiled regex)
CHECKS = [
    ("windows_drive_path", re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][A-Za-z0-9_.\-]{4,}")),
    ("users_dir", re.compile(r"(?i)[A-Za-z]:[\\/]{1,2}Users[\\/]")),
    ("hostname", re.compile(re.escape(HOST_PREFIX) + r"[A-Z0-9]{3,}")),
    ("username", re.compile(re.escape(LOCAL_USER), re.I)),
    ("local_project_dir", re.compile(re.escape(LOCAL_PROJECT), re.I)),
    ("prohibited_name", re.compile(r"(?i)\b" + _s("j", "ev"))),
    ("prohibited_fixture", re.compile(r"(?i)" + _s("jp", "_law"))),
    ("prohibited_source", re.compile(r"(?i)\b" + _s("sk", "eb") + r"\b")),
    ("secret_keyword", re.compile(r"(?i)\b(" + SECRET_WORDS + r")\b")),
    ("credential_token", re.compile(r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
                                    r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|"
                                    r"xox[baprs]-[A-Za-z0-9-]{10,}|"
                                    r"bearer\s+[A-Za-z0-9\-._~+/]{16,})", re.I)),
    ("credential_assignment", re.compile(r"(?i)(" + ASSIGN_KEYS + r")\s*[=:]\s*"
                                         r"[\"']?[A-Za-z0-9\-_./+]{16,}")),
]
INFO_CHECKS = [
    ("word_token", re.compile(r"(?i)\btoken")),
]

SKIP_DIRS = {".git", "build", "build-llama", "models", "work", "out", "data", "__pycache__"}
SKIP_EXT = {".exe", ".obj", ".o", ".a", ".lib", ".exp", ".dll", ".pyc", ".gguf"}


def list_files(root: str) -> list[str]:
    try:
        out = subprocess.run(["git", "-C", root, "ls-files", "-z"],
                             capture_output=True, check=True).stdout
        files = [p for p in out.decode("utf-8", "replace").split("\0") if p]
        if files:
            return files
    except Exception:
        pass
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            if os.path.splitext(name)[1].lower() in SKIP_EXT:
                continue
            found.append(os.path.relpath(os.path.join(dirpath, name), root).replace("\\", "/"))
    return sorted(found)


def decode(data: bytes) -> str:
    """Text files decode as UTF-8; binaries get a latin-1 view so ASCII leaks still match."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def main() -> int:
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    files = list_files(root)
    findings: list[dict] = []
    info_counts: dict[str, int] = {name: 0 for name, _ in INFO_CHECKS}

    for rel in files:
        path = os.path.join(root, rel)
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as fh:
            raw = fh.read()
        text = decode(raw).replace(REPO_URL, "<REPO_URL>")
        lines = text.splitlines() or [""]

        for name, rx in CHECKS:
            for m in rx.finditer(text):
                line_no = text.count("\n", 0, m.start()) + 1
                snippet = lines[line_no - 1].strip() if line_no - 1 < len(lines) else ""
                findings.append({
                    "file": rel, "line": line_no, "check": name,
                    "match": m.group(0)[:80], "snippet": snippet[:160],
                })
        for name, rx in INFO_CHECKS:
            info_counts[name] += len(rx.findall(text))

    print(f"scanned files : {len(files)}")
    print("whitelisted   : <REPO_URL> (exact string only)")
    for name, _ in CHECKS:
        n = sum(1 for f in findings if f["check"] == name)
        print(f"  {name:24s} {'FAIL' if n else 'ok  '}  {n}")
    for name, n in info_counts.items():
        print(f"  {name:24s} info  {n} (bare English word, not a credential)")

    if findings:
        print("\nFINDINGS:")
        for f in findings[:200]:
            print(f"  {f['file']}:{f['line']}  [{f['check']}]  {f['match']}  |  {f['snippet']}")
        if len(findings) > 200:
            print(f"  ... {len(findings) - 200} more")
        print(f"\nRESULT: FAIL ({len(findings)} findings)")
        return 1

    print("\nRESULT: PASS (0 findings)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
