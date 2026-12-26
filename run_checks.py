"""Run every lesson's checker and stop with an error if one of them doesn't get full marks.

    python run_checks.py            all the lessons
    python run_checks.py 15 26      only these

The checkers work offline: no weights or datasets are downloaded.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCORE = re.compile(r"^Score:? (\d+)/(\d+)", re.MULTILINE)
TIMEOUT = 600            # seconds for one checker


def run(folder: Path) -> tuple[bool, str, str]:
    """Run one checker inside its own folder. Returns (passed, summary, everything it printed)."""
    checker = f"check{folder.name.removeprefix('lesson')}.py"
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    try:
        done = subprocess.run([sys.executable, checker], cwd=folder, env=env, timeout=TIMEOUT,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8")
    except subprocess.TimeoutExpired:
        return False, f"no result after {TIMEOUT} seconds", ""
    if done.returncode != 0:
        return False, f"crashed (exit code {done.returncode})", done.stdout
    score = SCORE.search(done.stdout)
    if score is None:
        return False, "printed no score", done.stdout
    got, total = map(int, score.groups())
    return got == total and total > 0, f"{got}/{total}", done.stdout


def main() -> int:
    wanted = sys.argv[1:]
    folders = [ROOT / f"lesson{number}" for number in wanted] or sorted(ROOT.glob("lesson[0-9]*"))
    missing = [folder.name for folder in folders if not folder.is_dir()]
    if missing:
        print("No such lesson:", ", ".join(missing))
        return 2
    failed = []
    for folder in folders:
        passed, summary, output = run(folder)
        print(f"{'ok  ' if passed else 'FAIL'} {folder.name}: {summary}", flush=True)
        if not passed:
            failed.append(folder.name)
            print(output)
    print(f"\n{len(folders) - len(failed)} of {len(folders)} lessons passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
