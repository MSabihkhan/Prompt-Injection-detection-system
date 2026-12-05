"""Write docs/architecture.drawio (open and edit it in draw.io / diagrams.net).

    .venv/Scripts/python.exe docs/report/make_architecture_drawio.py
Export to PNG from draw.io (File > Export as > PNG), or headless with jgraph's export server:
    docker run -d --rm --name drawio-export -p 8765:8000 jgraph/export-server
    curl --data-urlencode "xml@docs/architecture.drawio" -d format=png -d scale=2 -d border=20 \n         -d bg=%23ffffff -o docs/architecture.png http://127.0.0.1:8765/
"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[1] / "architecture.drawio"
U = 100  # px per layout unit
H = 9.6  # layout height (units); draw.io's y axis points down

C1, C2, C3, C4, C5 = 1.75, 4.75, 7.75, 10.95, 14.15

ZONES = [  # (name, x, y_bottom, w, h, fill, stroke)
    ("CI/CD (GitHub Actions)", 0.2, 7.35, 12.75, 2.05, "#f1f7ee", "#5b9a48"),
    ("Data &amp; experiments (DVC + MLflow on DagsHub)", 0.2, 3.5, 9.15, 3.55, "#eef4fb", "#4a78b5"),
    ("Serving (Azure Container Apps)", 9.65, 4.95, 6.15, 2.1, "#fdf4e7", "#c98a2b"),
    ("Retraining (Airflow)", 0.2, 0.2, 9.15, 3.0, "#fbeeee", "#b5524a"),
    ("Monitoring &amp; feedback", 9.65, 0.2, 6.15, 4.45, "#f6eff9", "#8a5aa8"),
]
BOXES = {  # key: (cx, cy, w, h, title, subtitle)
    "repo": (C1, 8.2, 2.3, 0.95, "GitHub repo", "code, dvc.lock, workflows"),
    "ci": (C2, 8.2, 2.5, 0.95, "CI (every push)", "ruff, pytest, DVC data check,<br>Docker build + smoke test"),
    "cd": (C3, 8.2, 2.5, 0.95, "CD", "on CI pass on main or<br>model-promoted event"),
    "acr": (C4, 8.2, 2.3, 0.95, "Azure Container Registry", "API image + champion model"),
    "hf": (C1, 5.95, 2.3, 0.95, "Hugging Face", "dataset, pinned revision"),
    "dvc": (C2, 5.95, 2.5, 1.05, "DVC pipeline",
            "download, preprocess, split,<br>merge feedback, validate,<br>train, eval"),
    "mlflow": (C3, 5.95, 2.5, 0.95, "MLflow registry", "runs, versions,<br>champion alias"),
    "store": (2.0, 4.15, 2.3, 0.8, "DVC remote storage", "versioned data"),
    "api": (C4, 5.85, 2.35, 1.05, "FastAPI container", "/predict /classify<br>/drift /health"),
    "users": (C5, 5.85, 2.0, 1.05, "Clients / demo UI", ""),
    "db": (C4, 3.45, 2.35, 1.05, "Supabase Postgres", "predictions, api_requests,<br>feedback, drift_runs"),
    "judge": (C5, 3.45, 2.0, 1.05, "LLM judge", "Perplexity Decider<br>via OpenRouter"),
    "grafana": (C4, 1.3, 2.35, 0.95, "Grafana", "latency, error rate,<br>traffic, drift"),
    "drift": (C3, 1.45, 2.5, 1.0, "drift_daily", "KS + PSI on prompt<br>length and score"),
    "retrain": (C2 - 1.3, 1.45, 4.3, 1.0, "retrain_weekly",
                "snapshot feedback, dvc repro, dvc push,<br>eval gates, promote, trigger CD"),
}
RIGHT_TITLES = {"Serving (Azure Container Apps)", "Monitoring &amp; feedback"}  # keep titles clear of arrows
EDGES = [  # (from, side, to, side, label[, label offset -1..1]); nodes may be (key, position 0..1 on that side)
    ("repo", "r", "ci", "l", "push"),
    ("ci", "r", "cd", "l", "passes"),
    ("cd", "r", "acr", "l", "image"),
    ("acr", "b", "api", "t", "deploy revision", -0.22),
    ("mlflow", "t", "cd", "b", "champion model"),
    ("hf", "r", "dvc", "l", ""),
    ("dvc", "r", "mlflow", "l", "register"),
    ("dvc", "b", "store", "t", "dvc push"),
    ("users", "l", "api", "r", "HTTPS"),
    ("api", "b", "db", "t", "logs", -0.22),
    (("api", 0.85), "b", ("judge", 0.25), "t", "sampled prompts"),
    ("judge", "l", "db", "r", "labels"),
    ("db", "b", "grafana", "t", ""),
    ("db", "l", ("drift", 0.75), "t", "recent predictions"),
    ("drift", "l", "retrain", "r", "drift"),
    (("retrain", 0.163), "t", "store", "b", "data version"),
    (("retrain", 0.85), "t", ("mlflow", 0.35), "b", "new version"),
]


def cell_value(title, sub):
    v = f"<b>{title}</b>"
    if sub:
        v += f'<br><font style="font-size:11px" color="#52606d">{sub}</font>'
    return escape(v, {'"': "&quot;"})


def anchor(side, pos):
    p = 0.5 if pos is None else pos
    return {"t": (p, 0), "b": (p, 1), "l": (0, p), "r": (1, p)}[side]


def main():
    cells = []
    for i, (name, x, y, w, h, fill, stroke) in enumerate(ZONES):
        align = "right;spacingRight=12" if name in RIGHT_TITLES else "left;spacingLeft=12"
        style = (f"rounded=1;arcSize=3;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
                 f"strokeWidth=2;verticalAlign=top;align={align};spacingTop=4;fontStyle=1;"
                 f"fontSize=15;fontColor={stroke};")
        cells.append(f'<mxCell id="zone{i}" value="{name}" style="{style}" vertex="1" parent="1">'
                     f'<mxGeometry x="{x * U:.0f}" y="{(H - y - h) * U:.0f}" width="{w * U:.0f}" '
                     f'height="{h * U:.0f}" as="geometry"/></mxCell>')
    for key, (cx, cy, w, h, title, sub) in BOXES.items():
        style = ("rounded=1;arcSize=10;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor=#9aa5b1;"
                 "fontSize=13;fontColor=#1f2933;shadow=0;")
        cells.append(f'<mxCell id="{key}" value="{cell_value(title, sub)}" style="{style}" vertex="1" '
                     f'parent="1"><mxGeometry x="{(cx - w / 2) * U:.0f}" y="{(H - cy - h / 2) * U:.0f}" '
                     f'width="{w * U:.0f}" height="{h * U:.0f}" as="geometry"/></mxCell>')
    for i, (src, ss, dst, ds, label, *off) in enumerate(EDGES):
        (s, sp), (d, dp) = [(n, None) if isinstance(n, str) else n for n in (src, dst)]
        (ex, ey), (nx, ny) = anchor(ss, sp), anchor(ds, dp)
        style = ("edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=block;endFill=1;strokeWidth=1.6;"
                 "strokeColor=#3e4c59;fontSize=11;fontColor=#1f2933;labelBackgroundColor=#ffffff;"
                 f"exitX={ex};exitY={ey};exitDx=0;exitDy=0;entryX={nx};entryY={ny};entryDx=0;entryDy=0;")
        cells.append(f'<mxCell id="e{i}" value="{escape(label)}" style="{style}" edge="1" parent="1" '
                     f'source="{s}" target="{d}"><mxGeometry {f'x="{off[0]}" ' if off else ''}relative="1" '
                     f'as="geometry"/></mxCell>')

    xml = ('<mxfile host="app.diagrams.net"><diagram id="promptguard" name="PromptGuard architecture">'
           '<mxGraphModel dx="1600" dy="960" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" '
           'arrows="1" fold="1" page="0" pageScale="1" pageWidth="1600" pageHeight="960" math="0" shadow="0">'
           '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) +
           "</root></mxGraphModel></diagram></mxfile>\n")
    OUT.write_text(xml, encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
