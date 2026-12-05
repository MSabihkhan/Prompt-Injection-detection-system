"""Draw docs/architecture.png and docs/architecture.svg (PromptGuard system architecture).

    .venv/Scripts/python.exe docs/report/make_architecture.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "architecture"

INK, MUTED, LINE = "#1f2933", "#52606d", "#3e4c59"
C1, C2, C3, C4, C5 = 1.75, 4.75, 7.75, 10.95, 14.15  # column centres

ZONES = {  # name: (x, y, w, h, fill, edge)
    "CI/CD (GitHub Actions)": (0.2, 7.35, 12.75, 2.05, "#f1f7ee", "#5b9a48"),
    "Data & experiments (DVC + MLflow on DagsHub)": (0.2, 3.5, 9.15, 3.55, "#eef4fb", "#4a78b5"),
    "Serving (Azure Container Apps)": (9.65, 4.95, 6.15, 2.1, "#fdf4e7", "#c98a2b"),
    "Retraining (Airflow)": (0.2, 0.2, 9.15, 3.0, "#fbeeee", "#b5524a"),
    "Monitoring & feedback": (9.65, 0.2, 6.15, 4.45, "#f6eff9", "#8a5aa8"),
}
BOXES = {  # key: (cx, cy, w, h, title, subtitle)
    "repo": (C1, 8.2, 2.3, 0.95, "GitHub repo", "code, dvc.lock,\nworkflows"),
    "ci": (C2, 8.2, 2.5, 0.95, "CI (every push)", "ruff, pytest, DVC data\ncheck, Docker smoke"),
    "cd": (C3, 8.2, 2.5, 0.95, "CD", "on CI pass on main or\nmodel-promoted event"),
    "acr": (C4, 8.2, 2.3, 0.95, "Azure Container\nRegistry", ""),
    "hf": (C1, 5.95, 2.3, 0.95, "Hugging Face", "dataset, pinned\nrevision"),
    "dvc": (C2, 5.95, 2.5, 1.05, "DVC pipeline", "download > preprocess >\nsplit > merge feedback >\nvalidate > train > eval"),
    "mlflow": (C3, 5.95, 2.5, 0.95, "MLflow registry", "runs, versions,\nchampion alias"),
    "store": (C2, 4.15, 2.5, 0.8, "DVC remote storage", "versioned data"),
    "api": (C4, 5.85, 2.35, 1.05, "FastAPI container", "/predict /classify\n/drift /health"),
    "users": (C5, 5.85, 2.0, 1.05, "Clients /\ndemo UI", ""),
    "db": (C4, 3.45, 2.35, 1.05, "Supabase Postgres", "predictions, api_requests,\nfeedback, drift_runs"),
    "judge": (C5, 3.45, 2.0, 1.05, "LLM judge", "Perplexity Decider\nvia OpenRouter"),
    "grafana": (C4, 1.3, 2.35, 0.95, "Grafana", "latency, error rate,\ntraffic, drift"),
    "drift": (C3, 1.45, 2.5, 1.0, "drift_daily", "KS + PSI on prompt\nlength and score"),
    "retrain": (C2 - 1.3, 1.45, 4.3, 1.0, "retrain_weekly",
                "snapshot feedback > dvc repro > dvc push >\neval gates > promote > trigger CD"),
}
RIGHT_TITLES = {"Serving (Azure Container Apps)", "Monitoring & feedback"}  # keep clear of arrows
ARROWS = [  # (from, (side, dx), to, (side, dx), label[, position along arrow 0..1])
    ("repo", ("r", 0), "ci", ("l", 0), "push"),
    ("ci", ("r", 0), "cd", ("l", 0), "passes"),
    ("cd", ("r", 0), "acr", ("l", 0), "image"),
    ("acr", ("b", 0), "api", ("t", 0), "deploy\nrevision"),
    ("mlflow", ("t", 0), "cd", ("b", 0), "champion\nmodel"),
    ("hf", ("r", 0), "dvc", ("l", 0), ""),
    ("dvc", ("r", 0), "mlflow", ("l", 0), "register"),
    ("dvc", ("b", 0), "store", ("t", 0), "dvc push"),
    ("users", ("l", 0), "api", ("r", 0), "HTTPS"),
    ("api", ("b", 0), "db", ("t", 0), "logs", 0.3),
    ("api", ("b", 0.9), "judge", ("t", -0.6), "sampled\nprompts"),
    ("judge", ("l", 0), "db", ("r", 0), "labels"),
    ("db", ("b", 0), "grafana", ("t", 0), ""),
    ("db", ("l", 0), "drift", ("t", 0.6), "recent\npredictions"),
    ("drift", ("l", 0), "retrain", ("r", 0), "drift"),
    ("retrain", ("t", 0.6), "store", ("b", -0.6), "data\nversion"),
    ("retrain", ("t", 1.6), "mlflow", ("b", -0.4), "new version", 0.3),
]


def anchor(key, side, dx):
    cx, cy, w, h, *_ = BOXES[key]
    if side == "t":
        return cx + dx, cy + h / 2
    if side == "b":
        return cx + dx, cy - h / 2
    return (cx - w / 2 if side == "l" else cx + w / 2), cy + dx


def main():
    fig, ax = plt.subplots(figsize=(16, 9.6))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.6)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    for name, (x, y, w, h, fill, edge) in ZONES.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fill, ec=edge, lw=1.4, zorder=0))
        right = name in RIGHT_TITLES
        ax.text(x + w - 0.15 if right else x + 0.15, y + h - 0.1, name,
                ha="right" if right else "left", va="top", fontsize=11,
                fontweight="bold", color=edge, zorder=1)

    for key, (cx, cy, w, h, title, sub) in BOXES.items():
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec="#9aa5b1", lw=1.1, zorder=2))
        if sub:
            ax.text(cx, cy + h / 2 - 0.1, title, ha="center", va="top", fontsize=10.5,
                    fontweight="bold", color=INK, zorder=3)
            ax.text(cx, cy - 0.13, sub, ha="center", va="center", fontsize=8.5, color=MUTED,
                    zorder=3, linespacing=1.2)
        else:
            ax.text(cx, cy, title, ha="center", va="center", fontsize=10.5, fontweight="bold",
                    color=INK, zorder=3, linespacing=1.2)

    for a, (sa, da), b, (sb, db), label, *pos in ARROWS:
        p, q = anchor(a, sa, da), anchor(b, sb, db)
        t = pos[0] if pos else 0.5
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=1.3,
                                     color=LINE, shrinkA=1, shrinkB=1, zorder=4))
        if label:
            ax.text(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, label, ha="center", va="center",
                    fontsize=8.2, color=INK, zorder=5, linespacing=1.1,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.95))

    fig.tight_layout(pad=0.3)
    for ext in ("png", "svg"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=200 if ext == "png" else None)
    print(f"Wrote {OUT}.png and {OUT}.svg")


if __name__ == "__main__":
    main()
