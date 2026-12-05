"""Build the Phase 2 submission zip: <GroupRollNumbers>_Phase2.zip.

Contents: every git-tracked file (source, API/UI, tests, Dockerfile, docker-compose.yml, workflows,
DVC files, requirements, README, ...) plus the architecture diagram and the report PDFs.
Excluded automatically because they are untracked/gitignored: data/, model/, .git/, .venv/,
__pycache__/, mlruns/, reports/, .env, .dvc/config.local. A size/extension guard refuses model weights.

    .venv/Scripts/python.exe docs/report/make_submission_zip.py
"""
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROLLS = ["23L-0654", "23L-3019", "23L-0752"]  # Sabih, Munam, Fatima
OUT = ROOT / "docs" / "report" / f"{'_'.join(ROLLS)}_Phase2.zip"
EXTRA = ["docs/architecture.png", "docs/architecture.drawio",
         "docs/report/PromptGuard_Phase2_Report.pdf", "docs/report/PromptGuard_Report.pdf"]
BLOCKED_SUFFIXES = {".skops", ".pkl", ".joblib", ".pt", ".bin", ".safetensors", ".onnx", ".zip"}
MAX_BYTES = 5 * 1024 * 1024
TOP = "PromptGuard"


def main() -> int:
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True,
                             text=True).stdout.split("\0")
    files = sorted({f for f in tracked if f} | {f for f in EXTRA if (ROOT / f).exists()})
    missing = [f for f in EXTRA if not (ROOT / f).exists()]

    skipped = []
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in files:
            path = ROOT / rel
            if not path.is_file():  # deleted but still tracked
                continue
            if path.suffix.lower() in BLOCKED_SUFFIXES or path.stat().st_size > MAX_BYTES:
                skipped.append(rel)
                continue
            z.write(path, f"{TOP}/{rel}")

    with zipfile.ZipFile(OUT) as z:
        names = z.namelist()
    print(f"Wrote {OUT.name}: {len(names)} files, {OUT.stat().st_size / 1e6:.2f} MB")
    if skipped:
        print("Skipped (weights or > 5 MB):", ", ".join(skipped))
    if missing:
        print("Not found (build them first):", ", ".join(missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
