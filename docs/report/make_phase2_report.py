"""Build docs/report/PromptGuard_Phase2_Report.pdf (plain academic style, same as the Phase 1 report).

Screenshots are read from docs/report/screenshots/; missing ones render as labelled placeholders.
Needs reportlab (pip install reportlab):
    .venv/Scripts/python.exe docs/report/make_phase2_report.py
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Table, TableStyle

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[1]
OUT = REPORT / "PromptGuard_Phase2_Report.pdf"
SHOTS = REPORT / "screenshots"
DIAGRAM = ROOT / "docs" / "architecture.png"

LIVE_URL = "https://promptguard-api.braverock-5c8ef3a6.centralindia.azurecontainerapps.io/"
GITHUB = "https://github.com/MSabihkhan/Prompt-Injection-detection-system"
DAGSHUB = "https://dagshub.com/MSabihkhan/Prompt-Injection-detection-system"
MLFLOW = "https://dagshub.com/MSabihkhan/Prompt-Injection-detection-system.mlflow"

FONT, BOLD = "Helvetica", "Helvetica-Bold"
TITLE = ParagraphStyle("Title", fontName=BOLD, fontSize=18, leading=22, spaceAfter=8)
AUTHOR = ParagraphStyle("Author", fontName=FONT, fontSize=10, leading=15, spaceAfter=12)
H1 = ParagraphStyle("H1", fontName=BOLD, fontSize=14, leading=17, spaceBefore=16, spaceAfter=7, keepWithNext=1)
H2 = ParagraphStyle("H2", fontName=BOLD, fontSize=10.5, leading=13, spaceBefore=8, spaceAfter=2, keepWithNext=1)
BODY = ParagraphStyle("Body", fontName=FONT, fontSize=9.8, leading=13)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=9.3, leading=11.5)
CELL_B = ParagraphStyle("CellB", parent=CELL, fontName=BOLD)
CAP = ParagraphStyle("Cap", parent=BODY, fontSize=9, leading=11, alignment=TA_CENTER, spaceBefore=3,
                     spaceAfter=10)
RULE = colors.HexColor("#999999")
WIDTH = A4[0] - 4.2 * cm - 12  # usable frame width (margins + frame padding)


def link(url: str) -> str:
    return f'<link href="{url}">{url}</link>' if url.startswith("http") else url


def rule_table(rows, widths):
    data = [[Paragraph(h, CELL_B) for h in rows[0]]]
    data += [[Paragraph(r[0], CELL_B)] + [Paragraph(c, CELL) for c in r[1:]] for r in rows[1:]]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def picture(path: Path, caption: str, height_cm: float, placeholder: str):
    if path.exists():
        img = Image(str(path))
        scale = min(WIDTH / img.imageWidth, height_cm * cm / img.imageHeight)
        img.drawWidth, img.drawHeight = img.imageWidth * scale, img.imageHeight * scale
        body = Table([[img]], colWidths=[WIDTH])
        body.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("BOX", (0, 0), (-1, -1), 0.5, RULE)]))
    else:
        body = Table([[Paragraph(f"Screenshot pending: {placeholder}", CAP)]], colWidths=[WIDTH],
                     rowHeights=[height_cm * cm * 0.45])
        body.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, RULE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return KeepTogether([body, Paragraph(caption, CAP)])


def shot(name: str, caption: str, height_cm: float = 6.2):
    return picture(SHOTS / name, caption, height_cm, name)


def section(title: str, text: str):
    return [Paragraph(title, H2), Paragraph(text, BODY)]


story = [
    Paragraph("PromptGuard: Productionized Prompt Injection Detection (Phase 2)", TITLE),
    Paragraph("Sabih Khan: 23L-0654<br/>Abdul Munam Aziz: 23L-3019<br/>Fatima Mazhar: 23L-0752", AUTHOR),

    Paragraph("Links", H1),
    rule_table([
        ["Resource", "Link"],
        ["Live API / demo UI", link(LIVE_URL)],
        ["GitHub repository", link(GITHUB)],
        ["DagsHub (DVC remote)", link(DAGSHUB)],
        ["MLflow tracking + registry", link(MLFLOW)],
    ], [4.4 * cm, WIDTH - 4.4 * cm]),

    Paragraph("Architecture", H1),
    picture(DIAGRAM, "System architecture: data and experiments on DagsHub, CI/CD on GitHub Actions, serving "
            "on Azure Container Apps, monitoring and feedback in Supabase and Grafana, retraining in Airflow.",
            9.5, "docs/architecture.png"),

    Paragraph("Evidence", H1),
    shot("ci_cd.png", "CI (lint, tests, DVC data check, Docker smoke test) and CD (deploy to Azure) passing"),
    shot("containers.png", "Full stack running with one command: docker compose up (API, Grafana, Airflow, Postgres)"),
    shot("grafana.png", "Grafana monitoring: request rate, 5xx/4xx error rate, p95 latency, drift"),
    shot("logs.png", "Structured request logs from the deployed API (Azure Container Apps log stream)", 5.0),
    shot("live_api.png", "Live deployed API on Azure: /predict response and demo UI"),

    Paragraph("Project summary", H1),
]

story += section(
    "Goal",
    "PromptGuard screens text before it reaches an LLM and flags likely prompt-injection attempts, returning a "
    "label and score. The focus is on operating a model end to end: versioning, gating, shipping, monitoring and "
    "retraining, with a lightweight CPU model (TF-IDF + linear SVM).")
story += section(
    "Data and experiments (Phase 1)",
    "A DVC pipeline (download, preprocess, split, export/merge feedback, validate, train, eval) reproduces the "
    "dataset from a pinned Hugging Face revision; data versions live on DagsHub. Validation stops the pipeline on "
    "bad data or split leakage. Training sweeps 10 models in MLflow; evaluation picks the threshold on out-of-fold "
    "scores and gates on test recall and precision. A model becomes champion only if it passes and beats the "
    "current one; every run is tagged with the data checksums it used.")
story += section(
    "Inference API",
    "A FastAPI service exposes /predict (and /classify, /classify/batch), /health and /drift, with API-key auth "
    "and a simple demo page. Each prediction is logged without the prompt text; each API call is logged with "
    "its status code and latency.")
story += section(
    "Containerization",
    "The API image bundles the champion model, so it needs no registry access at runtime. One docker-compose.yml "
    "starts the full stack: API, Grafana and Airflow, plus an optional local Postgres.")
story += section(
    "CI/CD",
    "GitHub Actions runs on every push: ruff, pytest, a DVC data check (data matches dvc.lock and passes "
    "validation) and a Docker build with a live smoke test. When CI passes on main, CD exports the champion, "
    "builds and pushes the image to Azure Container Registry and rolls it out to Azure Container Apps, logging in "
    "with OIDC (no stored cloud password).")
story += section(
    "Monitoring, drift and retraining",
    "Grafana charts traffic, latency, error rates, score distributions and drift from Supabase. A daily Airflow "
    "job tests recent predictions against the training data (KS test + PSI). An optional LLM judge (Perplexity "
    "Decider via OpenRouter) re-labels sampled prompts and stores confident disagreements as feedback. On drift "
    "or weekly, retraining snapshots that feedback, rebuilds the training set through DVC, retrains and gates the "
    "model, and after a promotion triggers CD so the new champion is deployed automatically.")


def main():
    SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2.1 * cm, rightMargin=2.1 * cm, topMargin=1.8 * cm,
                      bottomMargin=1.8 * cm, title="PromptGuard Phase 2 Report",
                      author="Sabih Khan, Abdul Munam Aziz, Fatima Mazhar").build(story)
    names = ["ci_cd.png", "containers.png", "grafana.png", "logs.png", "live_api.png"]
    missing = [n for n in names if not (SHOTS / n).exists()]
    print(f"Wrote {OUT}" + (f" (placeholders: {', '.join(missing)})" if missing else ""))


if __name__ == "__main__":
    main()
