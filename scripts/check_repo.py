"""Run repository checks that need no GPU and no network."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT_SUFFIXES = {".md", ".sh", ".py", ".json", ".txt", ".conf"}
failures = []
skipped = []


def fail(message):
    failures.append(message)
    print("FAIL: " + message)


def repository_files():
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-s"], capture_output=True, text=True, check=True)
    files = {}
    for line in tracked.stdout.splitlines():
        meta, name = line.split("\t", 1)
        files[name] = meta.split()[0]
    untracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--others", "--exclude-standard"],
                               capture_output=True, text=True, check=True)
    for name in untracked.stdout.splitlines():
        files.setdefault(name, None)
    return files


def check_scripts(files):
    bash = shutil.which("bash")
    if os.name == "nt":
        git = shutil.which("git")
        bash = None
        if git:
            for base in Path(git).resolve().parents:
                for candidate in (base / "bin" / "bash.exe", base / "usr" / "bin" / "bash.exe"):
                    if candidate.exists():
                        bash = str(candidate)
                        break
                if bash:
                    break
    for name in sorted(files):
        if not name.startswith("scripts/") or not name.endswith(".sh"):
            continue
        path = ROOT / name
        data = path.read_bytes()
        if not re.match(rb"#!(/bin/bash|/usr/bin/env bash)\n", data):
            fail(name + ": expected a bash shebang and LF line endings")
        if b"\r" in data:
            fail(name + ": contains CR line endings")
        mode = files[name]
        executable = mode == "100755" if mode else None
        if executable is False:
            fail(name + ": must be executable")
        if bash:
            result = subprocess.run([bash, "-n", str(path)], capture_output=True, text=True)
            if result.returncode:
                diagnostic = result.stderr.strip() or result.stdout.strip()
                if "CreateFileMapping" in diagnostic and "Win32 error 5" in diagnostic:
                    # Only bash -n needs bash: keep checking shebangs, CR and modes for the remaining scripts.
                    bash = None
                    continue
                fail(name + ": bash -n: " + diagnostic)
        else:
            skipped.append("bash -n " + name)
    if not bash:
        print("note: Git Bash could not start in this environment; bash -n was skipped for some scripts")
    if any(name.startswith("scripts/") and name.endswith(".sh") and not files[name] for name in files):
        print("note: untracked shell scripts have no Git executable mode until staged")


FENCE = re.compile(r"```([A-Za-z0-9]*)\n(.*?)```", re.S)
SCRIPT_REF = re.compile(r"(?<![\w./])scripts[/\\]([A-Za-z0-9_.-]+)")


def check_commands(files):
    docs = [ROOT / "README.md", ROOT / "AGENTS.md", *sorted((ROOT / "docs").glob("*.md"))]
    for doc in docs:
        text = doc.read_text(encoding="utf-8")
        for name in sorted(set(SCRIPT_REF.findall(text))):
            rel = "scripts/" + name
            if rel not in files:
                fail(doc.name + " refers to missing " + rel)
        for language, body in FENCE.findall(text):
            for line in body.splitlines():
                for name in SCRIPT_REF.findall(line):
                    rel = "scripts/" + name
                    if rel not in files:
                        continue
                    direct = re.search(r"(^|[\s;&|(])(\./)?scripts/%s\b" % re.escape(name), line)
                    mode = files[rel]
                    executable = mode == "100755" if mode else None
                    if language in ("bash", "sh", "") and name.endswith(".sh") and direct and executable is False:
                        fail(doc.name + " runs non-executable " + rel)


LINK = re.compile(r"\]\(([^)\s]+)\)")


def check_text(files):
    for name in sorted(files):
        path = ROOT / name
        if path.suffix not in TEXT_SUFFIXES:
            continue
        data = path.read_bytes()
        for number, line in enumerate(data.split(b"\n"), 1):
            bad = [char for char in line if char < 32 and char not in (9, 13)]
            if bad:
                fail("%s:%d: control character 0x%02x" % (name, number, bad[0]))
        if path.suffix == ".md":
            for target in LINK.findall(data.decode("utf-8", "replace")):
                target = target.strip("<>")
                if re.match(r"[a-z]+:", target) or target.startswith("#"):
                    continue
                destination = (path.parent / target.split("#", 1)[0]).resolve()
                if not destination.exists():
                    fail(name + ": link target does not exist: " + target)


def check_published_results():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    required = (
        r"All 128 backend operations ran; every case passed except 14 known f16 rope precision cases",
        r"\| Qwen3-0\.6B Q4_K_M \| 33\.1 tokens/s \|",
        r"perplexity is 17\.2658 over 16 chunks of GPL-3 text at context 256",
    )
    for pattern in required:
        if not re.search(pattern, readme):
            fail("README.md does not contain the recorded Fermi result: " + pattern)


def main():
    try:
        files = repository_files()
    except (OSError, subprocess.CalledProcessError) as exc:
        print("cannot inspect repository files: %s" % exc, file=sys.stderr)
        return 2
    checks = (("scripts", lambda: check_scripts(files)),
              ("README commands", lambda: check_commands(files)),
              ("text and links", lambda: check_text(files)),
              ("published results", check_published_results))
    for name, check in checks:
        before = len(failures)
        try:
            check()
        except Exception as exc:
            fail("%s check crashed: %r" % (name, exc))
        print("%-18s %s" % (name, "ok" if len(failures) == before else "FAILED"))
    if failures:
        print("%d PROBLEM(S)" % len(failures))
    elif skipped:
        print("REPOSITORY CHECKS PASSED WITH SKIPS: " + ", ".join(skipped))
    else:
        print("ALL REPOSITORY CHECKS PASSED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
