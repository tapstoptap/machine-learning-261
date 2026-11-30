"""Build reports/report.pdf from the Markdown sections and result CSVs.

Needs: pip install markdown-it-py weasyprint
Run from the repository root: python reports/build_report.py
"""

import csv
import re
from pathlib import Path

from markdown_it import MarkdownIt
from weasyprint import HTML

REPORTS = Path(__file__).resolve().parent
BLOB = "https://github.com/tapstoptap/machine-learning-261/blob/v1.0-submission/"
SECTIONS = [
    ("2. Task 1: Tabular data", "tabular_report.md"),
    ("3. Task 2: Text data", "t2_text.md"),
    ("4. Task 3: Image data", "image_report.md"),
]

CSS = """
@page { size: A4; margin: 16mm 14mm 18mm; @bottom-center { content: counter(page); font-size: 8pt; } }
body { font-family: "DejaVu Serif", serif; font-size: 9.2pt; line-height: 1.42; color: #111; }
h1, h2, h3, h4 { font-family: "DejaVu Sans", sans-serif; line-height: 1.25; break-after: avoid; }
h1 { font-size: 15pt; border-bottom: 1.5pt solid #333; padding-bottom: 3pt; margin-top: 18pt; }
h2 { font-size: 11.5pt; margin-top: 13pt; }
h3 { font-size: 10pt; }
h1.task { break-before: page; }
table { border-collapse: collapse; width: 100%; font-size: 7.1pt; margin: 7pt 0; }
th, td { border: 0.5pt solid #999; padding: 2pt 3pt; text-align: left; vertical-align: top; overflow-wrap: break-word; }
th { background: #eee; }
tr { break-inside: avoid; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 0.86em; overflow-wrap: anywhere; }
pre { white-space: pre-wrap; background: #f5f5f5; padding: 5pt; }
img { display: block; margin: 6pt auto; max-width: 100%; max-height: 105mm; }
td img { max-height: 62mm; }
img[src$="tabular_eda_categories.png"], img[src$="image_eda_samples.png"] { max-height: 220mm; width: 100%; object-fit: contain; }
a { color: #14487a; text-decoration: none; overflow-wrap: anywhere; }
hr { display: none; }
"""

md = MarkdownIt("commonmark", {"html": True}).enable("table")


def read_rows(name):
    with open(REPORTS / "results" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick(rows, **match):
    found = [r for r in rows if all(r[k] == v for k, v in match.items())]
    if len(found) != 1:
        raise ValueError(f"expected one row for {match}, found {len(found)}")
    return found[0]


def summary_table():
    tab = read_rows("tabular_comparison.csv")
    base = read_rows("tabular_baseline.csv")[0]
    text = read_rows("text.csv")
    image = read_rows("image.csv")
    ablation = read_rows("image_ablation.csv")
    f1 = lambda r: r.get("test_f1_macro") or r["f1_macro"]
    acc = lambda r: r.get("test_accuracy") or r["accuracy"]
    entries = [
        ("T1", "Majority baseline", base),
        ("T1", "Random forest (traditional, selected by CV)", pick(tab, family="traditional")),
        ("T1", "MLP (deep learning)", pick(tab, family="mlp")),
        ("T2", "TF-IDF + linear SVM", pick(text, representation="tfidf", classifier="svm")),
        ("T2", "MiniLM + linear SVM", pick(text, representation="minilm", classifier="svm")),
        ("T3", "HOG + PCA(90%) + logistic regression", pick(ablation, ablation_id="2")),
        ("T3", "ViT-B/16 + logistic regression (main grid)", pick(image, config_id="7")),
        ("T3", "ViT-B/16 + PCA(95%) + RBF-SVM (ablation)", pick(ablation, ablation_id="9")),
    ]
    lines = ["| Task | Pipeline | Test accuracy | Test macro F1 |", "|---|---|---:|---:|"]
    for task, label, row in entries:
        lines.append(f"| {task} | {label} | {float(acc(row)):.4f} | {float(f1(row)):.4f} |")
    return "\n".join(lines)


def absolute_links(text):
    """Point relative file links (not images) at the tagged files on GitHub."""
    def fix(match):
        label, target = match.groups()
        if re.match(r"(https?:|mailto:|#)", target):
            return match.group(0)
        path = target[3:] if target.startswith("../") else "reports/" + target
        return f"[{label}]({BLOB}{path})"
    return re.sub(r"(?<!!)\[((?:[^\[\]]|\[[^\]]*\])*)\]\(([^)\s]+)\)", fix, text)


def section(title, filename):
    text = (REPORTS / filename).read_text(encoding="utf-8")
    text = text.split("\n", 1)[1]  # drop the file's own title
    if not re.search(r"^## ", text, re.M):
        raise ValueError(f"{filename} has no second-level headings")
    number = title.split(".")[0]  # nest the section's own numbering under the report's
    text = re.sub(r"^(##+) (\d+(?:\.\d+)?)\.? ", rf"\1 {number}.\2 ", text, flags=re.M)
    text = text.replace("Section 5 reports", f"Section {number}.5 reports")
    return f'<h1 class="task">{title}</h1>\n' + md.render(absolute_links(text))


def main():
    front = (REPORTS / "report_front.md").read_text(encoding="utf-8")
    front = front.replace("<!-- SUMMARY -->", summary_table())
    back = (REPORTS / "report_back.md").read_text(encoding="utf-8")
    body = md.render(front)
    body += "".join(section(*item) for item in SECTIONS)
    body += md.render(back).replace("<h1>", '<h1 class="task">', 1)
    html = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>CO3117 Machine Learning Assignment</title><style>{CSS}</style></head><body>{body}</body></html>'
    out = REPORTS / "report.pdf"
    HTML(string=html, base_url=str(REPORTS) + "/").write_pdf(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
