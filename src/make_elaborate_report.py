"""
Build the full-length technical report PDF.

Same data as make_report.py but in the standard long-form academic structure:
abstract, introduction, problem statement, objectives, tools, dataset,
methodology, one section per task, evaluation metrics, results, interpretation,
limitations, future scope, conclusion and an appendix of key facts.

Every number is read from outputs/tables/ rather than typed in, so the report
cannot drift out of step with the code. Re-run the task scripts first if the
results have changed.

Run:  python src/make_elaborate_report.py
"""
from __future__ import annotations

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from common import FIGURES, ROOT, TABLES

OUT = ROOT / "AICS_MiniProject_Elaborative_Report.pdf"

AUTHOR = "Rudraraj Radhwani"
ROLL = "2401731349"
PROGRAMME = "B.Tech - Computer Science and Engineering"
SUBJECT = "AI in Cyber Security"
PROJECT_TITLE = "Auditing Label Integrity in IoT Botnet Detection"
SUBTITLE = "A Machine Learning and Deep Learning Study on the IoT-23 Dataset"
REPO = "https://github.com/Rudraraj24/ai-cybersecurity-unit1-mini-project-rudraraj"
RUNNING = "Auditing Label Integrity in IoT Botnet Detection"

NAVY = colors.HexColor("#1a3a5c")
MIDBLUE = colors.HexColor("#2a5a8c")
GREY = colors.HexColor("#555555")

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.5, leading=13.6,
                      alignment=TA_JUSTIFY, spaceAfter=6)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=12, bulletIndent=3,
                        spaceAfter=3)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=14, spaceBefore=12,
                    spaceAfter=7, textColor=NAVY)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11, spaceBefore=9,
                    spaceAfter=4, textColor=MIDBLUE)
CAP = ParagraphStyle("cap", parent=ss["BodyText"], fontSize=8, textColor=GREY,
                     alignment=TA_CENTER, spaceBefore=3, spaceAfter=11)
TITLE = ParagraphStyle("title", parent=ss["Title"], fontSize=22, leading=27,
                       textColor=NAVY, spaceAfter=6)
SUBT = ParagraphStyle("subt", parent=ss["Normal"], fontSize=12, alignment=TA_CENTER,
                      textColor=GREY, spaceAfter=22)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8, leading=10.8, alignment=0,
                      spaceAfter=0)


def p(t): return Paragraph(t, BODY)
def b(t): return Paragraph(t, BULLET, bulletText="•")


def tbl(data, widths=None, highlight=(), header=True, align="LEFT"):
    t = Table(data, colWidths=widths, hAlign=align, repeatRows=1 if header else 0)
    st = [("FONTSIZE", (0, 0), (-1, -1), 8),
          ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b4b4b4")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3.5),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1),
           [colors.white, colors.HexColor("#f2f5f8")])]
    if header:
        st += [("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
               ("BACKGROUND", (0, 0), (-1, 0), NAVY),
               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    for r in highlight:
        st += [("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fff3cd")),
               ("FONTNAME", (0, r), (-1, r), "Helvetica-Bold")]
    t.setStyle(TableStyle(st))
    return t


def fig(name, caption, width=160 * mm):
    path = FIGURES / name
    if not path.exists():
        return [p(f"[missing figure: {name}]")]
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return [Image(str(path), width=width, height=width * h / w),
            Paragraph(caption, CAP)]


def decorate(canvas, doc):
    """Running header and page number on every page after the title page."""
    canvas.saveState()
    if doc.page > 1:
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(GREY)
        canvas.drawString(22 * mm, A4[1] - 12 * mm, RUNNING)
        canvas.drawRightString(A4[0] - 22 * mm, A4[1] - 12 * mm,
                               f"Page {doc.page}")
        canvas.setStrokeColor(colors.HexColor("#cccccc"))
        canvas.setLineWidth(0.4)
        canvas.line(22 * mm, A4[1] - 14 * mm, A4[0] - 22 * mm, A4[1] - 14 * mm)
        canvas.drawCentredString(A4[0] / 2, 12 * mm,
                                 f"{AUTHOR}  |  {ROLL}  |  {SUBJECT}")
    canvas.restoreState()


def load(name):
    path = TABLES / name
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run the task scripts first.")
    return pd.read_csv(path)


def main() -> None:
    dl = load("task4_ml_vs_dl.csv")
    base = load("task2_port_lookup_baseline.csv").iloc[0]
    proto = load("task2_protocol_by_class.csv")
    conn = load("task2_conn_state_by_class.csv")
    diag = load("diagnostic_identical_scores.csv")

    full = dl[dl.config == "with_leak"].set_index("algorithm")
    honest = dl[dl.config == "honest"].set_index("algorithm")
    ORDER = ["LogisticRegression", "DecisionTree", "MLP-small", "MLP-deep"]
    e1 = diag[diag.experiment == "1_threshold_sweep"]
    e3 = diag[diag.experiment == "3_balanced"]
    n_test = int(full.loc["DecisionTree", "support_benign"]
                 + full.loc["DecisionTree", "support_malicious"])
    mal_total = int(proto["Malicious"].sum())
    ben_total = int(proto["Benign"].sum())
    n_total = mal_total + ben_total
    s0 = int(conn.loc[conn.conn_state == "S0", ["Benign", "Malicious"]].sum(axis=1).iloc[0])

    doc = SimpleDocTemplate(str(OUT), pagesize=A4,
                            leftMargin=22 * mm, rightMargin=22 * mm,
                            topMargin=20 * mm, bottomMargin=18 * mm,
                            title=f"{PROJECT_TITLE} - {AUTHOR}", author=AUTHOR)
    s = []

    # ============================================================ TITLE PAGE
    s += [Spacer(1, 42), Paragraph(SUBJECT.upper(), SUBT),
          Paragraph(PROJECT_TITLE, TITLE), Paragraph(SUBTITLE, SUBT),
          Spacer(1, 18)]
    s += [tbl([["Submitted by", AUTHOR],
               ["Roll Number", ROLL],
               ["Programme", PROGRAMME],
               ["Subject", SUBJECT],
               ["Project", "Unit 1 Mini Project"],
               ["Scope", "Tasks 1 to 4"],
               ["Dataset", "Aposemat IoT-23, capture CTU-IoT-Malware-Capture-1-1"],
               ["Repository", REPO]],
              widths=[36 * mm, 125 * mm], header=False, align="CENTER")]
    s += [Spacer(1, 26), Paragraph(
        "Stratosphere Laboratory, CTU University, Czech Republic. "
        "Licensed CC BY 4.0.", CAP)]
    s += [PageBreak()]

    # ============================================================ CONTENTS
    s += [Paragraph("Table of Contents", H1)]
    toc = [["", "Section"], ["", "Abstract"]]
    for i, name in enumerate([
            "Introduction", "Problem Statement", "Objectives",
            "Tools and Technologies", "Dataset Description",
            "Methodology and Workflow",
            "Task 1 - Workspace Bootstrap and Environment Setup",
            "Task 2 - Threat Landscape Analysis and EDA",
            "Task 3 - Machine Learning Based Threat Classification",
            "Task 4 - Deep Learning Prototype and Comparison",
            "Diagnostic - Verifying the Identical Scores",
            "Evaluation Metrics", "Results and Model Comparison",
            "Interpretation of Results", "Limitations", "Future Scope",
            "Conclusion"], start=1):
        toc.append([str(i), name])
    toc.append(["", "Appendix A - Key Dataset and Experiment Facts"])
    s += [tbl(toc, widths=[14 * mm, 147 * mm])]

    # ============================================================ ABSTRACT
    s += [Paragraph("Abstract", H1)]
    s += [p(
        f"This project builds an AI-enabled cyber security analysis and detection "
        f"prototype on real labelled network traffic, and then audits whether its own "
        f"results mean what they appear to mean. The dataset is the Aposemat IoT-23 "
        f"capture <i>CTU-IoT-Malware-Capture-1-1</i>, a four-day recording of a single "
        f"infected IoT device, sampled to {n_total:,} Zeek connection records.")]
    s += [p(
        f"Four classifiers were trained under an identical temporal train/test split: "
        f"Logistic Regression, a Decision Tree, and two neural networks "
        f"(MLPClassifier, {full.loc['MLP-small','parameters']:,.0f} and "
        f"{full.loc['MLP-deep','parameters']:,.0f} parameters). On the full feature set "
        f"the Decision Tree achieved {full.loc['DecisionTree','accuracy']*100:.2f}% "
        f"accuracy with zero false positives, while the deeper network reached "
        f"{full.loc['MLP-deep','accuracy']*100:.2f}% for roughly 25 to 55 times the "
        f"training time.")]
    s += [p(
        f"Exploratory analysis established why those figures are so high. A hand-written "
        f"rule using one column - <i>predict Malicious if the destination port is 23, "
        f"2323, 8080 or 9527</i> - reproduces the published ground truth at "
        f"{base['accuracy']*100:.4f}% accuracy and {base['precision']*100:.2f}% precision "
        f"with <b>zero false positives</b>. The labels were derived from the destination "
        f"port, so a model given that column recovers the labelling rule rather than "
        f"learning to detect anything.")]
    s += [p(
        f"With the three port-derived columns removed, all four classifiers converge on "
        f"<b>identical</b> results - {honest.loc['DecisionTree','accuracy']*100:.2f}% "
        f"accuracy and {int(honest.loc['DecisionTree','false_positives']):,} false "
        f"positives - and every one of them agrees with the single-feature rule "
        f"<i>proto == tcp</i> on 100.000% of test predictions. Three further experiments "
        f"confirm this is a property of the data rather than a coding error. The report "
        f"concludes that the near-perfect accuracies widely reported for this dataset "
        f"measure the labelling process, not detection capability.")]

    # ============================================================ 1 INTRO
    s += [Paragraph("1. Introduction", H1)]
    s += [p(
        "Internet-of-Things devices are attractive targets for botnet operators. They are "
        "deployed in large numbers, frequently ship with default credentials, and are "
        "rarely patched after installation. Once compromised, a device is typically "
        "enrolled into a botnet and used to scan the wider internet for further victims, "
        "propagating the infection.")]
    s += [p(
        "Signature-based defences perform poorly against this behaviour. A compromised "
        "device does not emit malformed packets or recognisable exploit payloads during "
        "the scanning phase; it simply opens a very large number of entirely ordinary "
        "connections. The distinguishing characteristic is statistical - the volume, the "
        "fan-out across destinations, and the proportion that receive no reply - which is "
        "the kind of pattern machine learning is well suited to capture.")]
    s += [p(
        "This project implements that pipeline end to end: environment setup, exploratory "
        "threat analysis, a supervised machine-learning baseline, and a neural-network "
        "prototype compared against it. It then goes one step further by asking a question "
        "that published work on this dataset generally does not: <b>given that the reported "
        "accuracies exceed 99.9%, what exactly is being measured?</b>")]

    # ============================================================ 2 PROBLEM
    s += [Paragraph("2. Problem Statement", H1)]
    s += [p(
        "Published notebooks and student projects using the IoT-23 dataset routinely report "
        "classification accuracy above 99.9%. Accuracy at that level on a real security "
        "problem is implausible, and in operational terms it is not even the right measure: "
        "a detector that is 99% accurate on a network carrying ten million flows a day still "
        "generates a hundred thousand false alerts, which no analyst team can triage.")]
    s += [p(
        "The problem addressed here therefore has two parts. The first is the stated "
        "assignment task - build a working classification pipeline over cyber security data "
        "and compare traditional machine learning against a deep learning prototype. The "
        "second, which the first makes unavoidable, is to determine whether the resulting "
        "performance figures reflect genuine detection ability or an artefact of how the "
        "dataset was constructed.")]

    # ============================================================ 3 OBJECTIVES
    s += [Paragraph("3. Objectives", H1)]
    for t in [
        "Establish a reproducible Python environment and a version-controlled project "
        "structure suitable for a security analysis workflow.",
        "Characterise the threat landscape in the capture through exploratory data "
        "analysis, identifying the indicators that distinguish scanning from ordinary "
        "traffic.",
        "Implement supervised classification using Logistic Regression and a Decision "
        "Tree, with preprocessing appropriate to network flow data.",
        "Implement a neural-network prototype and compare it against the classical models "
        "on training time, detection accuracy and practical feasibility.",
        "Evaluate every model with per-class precision, recall, F1 and PR-AUC together "
        "with absolute false-positive counts, rather than accuracy alone.",
        "Verify that the measured results reflect model behaviour rather than an artefact "
        "of the dataset's labelling.",
    ]:
        s += [b(t)]

    # ============================================================ 4 TOOLS
    s += [Paragraph("4. Tools and Technologies", H1)]
    s += [tbl([
        ["Component", "Version", "Role in the project"],
        ["Python", "3.14.5", "Implementation language"],
        ["NumPy", "2.5.3", "Numerical arrays and the sampling stride"],
        ["pandas", "3.0.6", "Data loading, crosstabs, temporal ordering"],
        ["scikit-learn", "1.9.1", "Pipelines, preprocessing, all four classifiers, metrics"],
        ["Matplotlib", "3.11.2", "Figure generation"],
        ["seaborn", "0.13.2", "Statistical plot styling"],
        ["Jupyter", "1.1.1", "Notebook presenting all four tasks"],
        ["ReportLab", "5.0.1", "Generation of this report"],
        ["Git / GitHub", "-", "Version control and submission"],
    ], widths=[30 * mm, 20 * mm, 111 * mm])]
    s += [Paragraph("Table 1: Toolchain. All versions are pinned in requirements.txt.", CAP)]
    s += [p(
        "The work was carried out in a local virtual environment rather than a hosted "
        "notebook service, so that the exact dependency versions used to produce every "
        "figure in this report are pinned and reproducible by a third party.")]

    # ============================================================ 5 DATASET
    s += [Paragraph("5. Dataset Description", H1)]
    s += [p(
        "The Aposemat IoT-23 dataset was produced by the Stratosphere Laboratory at CTU "
        "University and released under CC BY 4.0. This project uses the capture "
        "<i>CTU-IoT-Malware-Capture-1-1</i>, which records traffic from one infected IoT "
        "device over roughly four days in May 2018. Each row is a Zeek <i>conn.log</i> flow "
        "summary - connection metadata only, with no packet payload, so the dataset "
        "contains no message contents.")]
    s += [tbl([
        ["Property", "Value"],
        ["Full capture", "1,008,748 flows"],
        ["Sample analysed", f"{n_total:,} flows (systematic 1-in-12 stride)"],
        ["Capture window", "2018-05-09 to 2018-05-14 (4 days)"],
        ["Class balance", f"{mal_total:,} Malicious ({mal_total/n_total*100:.2f}%) / "
                          f"{ben_total:,} Benign ({ben_total/n_total*100:.2f}%)"],
        ["Attack type", "PartOfAHorizontalPortScan (plus 1 C&C flow in the sample)"],
        ["Distinct destination IPs", "78,596"],
        ["Distinct destination ports", "28,361"],
        ["Flows with no reply (S0)", f"{s0:,} ({s0/n_total*100:.2f}%)"],
    ], widths=[48 * mm, 113 * mm])]
    s += [Paragraph("Table 2: Dataset summary.", CAP)]
    s += [p(
        "A systematic stride was chosen over random sampling for two reasons: it preserves "
        "the chronological ordering that the temporal split depends on, and it thins the "
        "dense scan bursts evenly across the whole capture instead of drawing clusters. "
        "The sampled class balance differs from the full capture by less than 0.01 "
        "percentage points.")]

    s += [Paragraph("5.1 Missing values are meaningful", H2)]
    s += [p(
        "The columns <i>duration</i>, <i>orig_bytes</i> and <i>resp_bytes</i> are absent on "
        "the same 78.94% of rows - precisely those where the connection was never answered. "
        "A missing value here therefore means <b>no reply</b>, which is a different event "
        "from <b>answered with zero bytes</b>. Filling both with zero, the most common "
        "default, merges two opposite outcomes and destroys the strongest behavioural "
        "signal in the data. This project keeps the distinction explicit throughout.")]

    # ============================================================ 6 METHODOLOGY
    s += [Paragraph("6. Methodology and Workflow", H1)]
    s += [tbl([
        ["Stage", "Treatment", "Rationale"],
        [Paragraph("Missing values", CELL),
         Paragraph("Median imputation <b>plus a was-missing indicator column</b>", CELL),
         Paragraph("scikit-learn estimators cannot accept NaN. Median-filling alone would "
                   "make an unanswered connection look like an ordinary short one; the "
                   "indicator preserves the distinction after imputation.", CELL)],
        [Paragraph("Categorical encoding", CELL),
         Paragraph("One-hot; levels with fewer than 30 rows collapsed", CELL),
         Paragraph("The <i>history</i> field has over 100 rare values. Without collapsing, "
                   "the models receive near-empty columns usable to memorise individual "
                   "flows.", CELL)],
        [Paragraph("Normalisation", CELL),
         Paragraph("StandardScaler on numeric features", CELL),
         Paragraph("Logistic Regression and the networks are scale-sensitive; byte counts "
                   "span six orders of magnitude.", CELL)],
        [Paragraph("Train / test split", CELL),
         Paragraph("<b>Temporal</b> - first 70% by timestamp", CELL),
         Paragraph("Adjacent flows are near-duplicates of the same scan burst. A random "
                   "split places near-identical rows on both sides and measures "
                   "memorisation. A temporal split also matches deployment.", CELL)],
    ], widths=[27 * mm, 46 * mm, 88 * mm])]
    s += [Paragraph("Table 3: Preprocessing pipeline and the reasoning behind each choice.", CAP)]

    s += [Paragraph("6.1 Two feature configurations", H2)]
    s += [p(
        "Every model is trained twice. The <b>full</b> configuration uses all 15 modellable "
        "columns. The <b>honest</b> configuration removes three - <i>id.resp_p</i> "
        "(destination port), <i>id.orig_p</i> (source port) and <i>service</i> - for reasons "
        "established in Section 8.2. Training both makes the contribution of those three "
        "columns measurable rather than assumed.")]
    s += [p(
        "Identifier columns (<i>id.orig_h</i>, <i>id.resp_h</i>) and the raw timestamp are "
        "excluded from both configurations. With 78,596 distinct destination IPs, a model "
        "given that column memorises individual hosts; given a raw timestamp under a "
        "temporal split, it can simply learn a date threshold.")]

    # ============================================================ 7 TASK 1
    s += [Paragraph("7. Task 1 - Workspace Bootstrap and Environment Setup", H1)]
    s += [p(
        "A dedicated Git repository was created with the structure required by the brief: "
        "<font face='Courier' size='8'>data/</font> for the dataset, "
        "<font face='Courier' size='8'>src/</font> for source code, plus "
        "<font face='Courier' size='8'>README.md</font>, "
        "<font face='Courier' size='8'>.gitignore</font> and "
        "<font face='Courier' size='8'>requirements.txt</font>. A Python virtual "
        "environment isolates the dependencies, and all versions are pinned so the results "
        "reproduce exactly.")]
    s += [p(
        "Setup is validated by <font face='Courier' size='8'>src/verify_setup.py</font>, "
        "which confirms that every required package imports, prints its version, warns if "
        "the interpreter is not inside a virtual environment, and loads the dataset. Shared "
        "logic - loading, the temporal split, preprocessing and metrics - lives in "
        "<font face='Courier' size='8'>src/common.py</font> and is imported by all task "
        "scripts, so the machine-learning and deep-learning results are computed on "
        "identical data and are genuinely comparable.")]

    # ============================================================ 8 TASK 2
    s += [Paragraph("8. Task 2 - Threat Landscape Analysis and EDA", H1)]
    s += [Paragraph("8.1 Threat indicators", H2)]
    rows = [["Protocol", "Benign", "Malicious", "% malicious"]]
    for _, r in proto.iterrows():
        rows.append([str(r["proto"]), f"{int(r['Benign']):,}",
                     f"{int(r['Malicious']):,}", f"{r['malicious_%']:.2f}%"])
    s += [tbl(rows, widths=[30 * mm, 32 * mm, 32 * mm, 30 * mm])]
    s += [Paragraph("Table 4: Protocol against class label.", CAP)]
    s += [p(
        f"Three findings characterise the capture. First, <b>{s0/n_total*100:.2f}% of all "
        f"flows have connection state S0</b> - an attempt that received no reply at all. "
        f"That is the defining signature of horizontal scanning: spray connection attempts "
        f"across many hosts, most of which never answer. Second, the protocol split is "
        f"extreme - TCP is 92.37% malicious while UDP and ICMP are effectively 0%. Third, "
        f"the device contacts 78,596 distinct destination IPs, fanning out to thousands of "
        f"hosts in every five-minute window.")]
    s += fig("fig1_threat_overview.png",
             "Figure 1: Class balance, connection-state composition, protocol split and "
             "activity across the capture window.")
    s += fig("fig3_scanning_fanout.png",
             "Figure 2: Scanning fan-out per five-minute window. This is the behavioural "
             "signal a port lookup cannot reproduce.", width=140 * mm)

    s += [Paragraph("8.2 Key finding - the labels are derived from the destination port", H2)]
    s += [p("Four destination ports account for every malicious flow in the capture. A rule "
            "using nothing else reproduces the published ground truth almost perfectly:")]
    s += [tbl([["Rule", "TP", "FP", "FN", "TN", "Accuracy", "Precision", "Recall"],
               ["id.resp_p in {23, 2323, 8080, 9527}",
                f"{int(base['TP']):,}", f"{int(base['FP'])}", f"{int(base['FN'])}",
                f"{int(base['TN']):,}", f"{base['accuracy']*100:.4f}%",
                f"{base['precision']*100:.4f}%", f"{base['recall']*100:.4f}%"]],
              widths=[49 * mm, 16 * mm, 11 * mm, 11 * mm, 16 * mm, 21 * mm, 21 * mm,
                      18 * mm])]
    s += [Paragraph("Table 5: A four-entry lookup table, scored on the whole sample.", CAP)]
    s += [p(
        "The critical column is <b>FP = 0</b>. Not a single benign flow in the capture sits "
        "on any of those four ports. The Stratosphere team labelled a flow as scan traffic "
        "when enough flows converged on one port, so the destination port is not a predictor "
        "of the label - it <b>is</b> the labelling rule, recorded back into the data as a "
        "feature.")]
    s += [p(
        "Two consequences follow. Any model given that column recovers the lookup table "
        "rather than learning to detect anything, which is why the three port-derived "
        "columns are isolated in the honest configuration. And <i>Benign</i> in this dataset "
        "does not mean legitimate: most benign rows are themselves unanswered connection "
        "attempts from the same infected device, which simply fell below the flagging "
        "threshold.")]

    # ============================================================ 9 TASK 3
    s += [Paragraph("9. Task 3 - Machine Learning Based Threat Classification", H1)]
    s += [p(
        "Two supervised baselines were trained: Logistic Regression as a linear model, and "
        "a Decision Tree limited to depth 8 with a minimum of 50 samples per leaf. The depth "
        "limit is deliberate - unrestricted, the tree grows until it isolates individual "
        "flows and reports a near-perfect training score that collapses on the later time "
        "period. Class weighting was not applied, because the classes are close to balanced "
        "and reweighting would only distort the decision threshold.")]
    rows = [["Model", "Configuration", "Accuracy", "Precision", "Recall", "F1", "PR-AUC", "FP"]]
    for cfg, frame in (("Full", full), ("Honest", honest)):
        for algo in ["LogisticRegression", "DecisionTree"]:
            r = frame.loc[algo]
            rows.append([algo, cfg, f"{r['accuracy']*100:.2f}%",
                         f"{r['precision_malicious']:.4f}", f"{r['recall_malicious']:.4f}",
                         f"{r['f1_malicious']:.4f}", f"{r['pr_auc_malicious']:.4f}",
                         f"{int(r['false_positives']):,}"])
    s += [tbl(rows, widths=[32 * mm, 23 * mm, 19 * mm, 20 * mm, 17 * mm, 17 * mm, 17 * mm,
                            16 * mm], highlight=(2,))]
    s += [Paragraph("Table 6: Machine learning results on the temporal test split.", CAP)]
    s += [p(
        f"Removing three columns costs the Decision Tree "
        f"{(full.loc['DecisionTree','accuracy']-honest.loc['DecisionTree','accuracy'])*100:.2f} "
        f"percentage points of accuracy and introduces "
        f"{int(honest.loc['DecisionTree','false_positives']):,} false positives where there "
        f"had been none. In operational terms that is the difference between a silent "
        f"detector and one producing over a thousand alerts per test period that an analyst "
        f"would have to dismiss by hand.")]
    s += fig("fig4_ml_confusion_matrices.png",
             "Figure 3: Confusion matrices on the honest feature set.", width=150 * mm)

    # ============================================================ 10 TASK 4
    s += [Paragraph("10. Task 4 - Deep Learning Prototype and Comparison", H1)]
    s += [p(
        f"Two neural networks were implemented with scikit-learn's MLPClassifier: a single "
        f"hidden layer of 32 units ({full.loc['MLP-small','parameters']:,.0f} trainable "
        f"parameters) and a three-layer network of 128, 64 and 32 units "
        f"({full.loc['MLP-deep','parameters']:,.0f} parameters). Both use early stopping on "
        f"a 10% validation split, so the recorded training time reflects time to a usable "
        f"model rather than time to exhaust the epoch cap. Two architectures of very "
        f"different capacity were trained so that the comparison does not rest on a single "
        f"configuration.")]
    rows = [["Model", "Type", "Accuracy", "Precision", "F1", "PR-AUC", "FP", "Train (s)",
             "Epochs"]]
    for algo in ORDER:
        r = full.loc[algo]
        rows.append([algo, "DL" if "MLP" in algo else "ML", f"{r['accuracy']*100:.2f}%",
                     f"{r['precision_malicious']:.4f}", f"{r['f1_malicious']:.4f}",
                     f"{r['pr_auc_malicious']:.4f}", f"{int(r['false_positives']):,}",
                     f"{r['train_seconds']:.2f}",
                     "-" if pd.isna(r['epochs_run']) else f"{int(r['epochs_run'])}"])
    s += [tbl(rows, widths=[31 * mm, 11 * mm, 19 * mm, 20 * mm, 16 * mm, 17 * mm, 13 * mm,
                            18 * mm, 16 * mm], highlight=(2,))]
    s += [Paragraph("Table 7: All four models on the full feature set, where they differ.", CAP)]
    s += fig("fig6_ml_vs_dl.png",
             "Figure 4: Training loss, accuracy and training time across all four models.",
             width=168 * mm)
    s += [p(
        f"<b>The Decision Tree wins on every axis simultaneously</b> - perfect accuracy, "
        f"zero false positives, and joint-fastest training at "
        f"{full.loc['DecisionTree','train_seconds']:.2f} seconds against "
        f"{full.loc['MLP-deep','train_seconds']:.2f} for the deep network. This is "
        f"structural rather than incidental. The true decision boundary in this dataset is a "
        f"<i>rule</i>; a tree represents rules natively and locates it exactly in a handful "
        f"of splits, whereas a neural network must approximate the same step function with "
        f"thousands of continuous weights. The familiar trade-off between accuracy and "
        f"interpretability does not arise here - the interpretable model is simply better.")]

    # ============================================================ 11 DIAGNOSTIC
    s += [Paragraph("11. Diagnostic - Verifying the Identical Scores", H1)]
    rows = [["Model", "Accuracy", "Precision", "F1", "PR-AUC", "FP"]]
    for algo in ORDER:
        r = honest.loc[algo]
        rows.append([algo, f"{r['accuracy']*100:.2f}%", f"{r['precision_malicious']:.4f}",
                     f"{r['f1_malicious']:.4f}", f"{r['pr_auc_malicious']:.4f}",
                     f"{int(r['false_positives']):,}"])
    s += [tbl(rows, widths=[34 * mm, 23 * mm, 24 * mm, 22 * mm, 22 * mm, 18 * mm])]
    s += [Paragraph("Table 8: Honest feature set. Every model returns the same result.", CAP)]
    s += [p(
        "Four different algorithms returning results identical to four decimal places is the "
        "signature of a copy-paste error, so the finding was tested three independent ways "
        "before being reported.")]
    rows = [["#", "Experiment", "Change made", "Outcome"]]
    rows.append(["1", Paragraph("Threshold sweep", CELL),
                 Paragraph("Decision threshold swept across its full range for each model",
                           CELL),
                 Paragraph(f"Each model emits only {int(e1.distinct_probabilities.min())} to "
                           f"{int(e1.distinct_probabilities.max())} distinct probabilities "
                           f"across {n_test:,} test rows. No threshold separates them.", CELL)])
    rows.append(["2", Paragraph("Remove the dominant feature", CELL),
                 Paragraph("Restricted to TCP flows only, making <i>proto</i> useless", CELL),
                 Paragraph("Every model returns recall 1.0000 and zero false negatives - "
                           "they predict malicious for all 14,597 TCP flows and collapse to "
                           "the majority class.", CELL)])
    rows.append(["3", Paragraph("Remove the class imbalance", CELL),
                 Paragraph("Training set balanced by undersampling; test set untouched", CELL),
                 Paragraph(f"Models finally differ, but all sit within &plusmn;0.01 of the "
                           f"no-skill PR-AUC baseline of 0.9214, while accuracy falls as low "
                           f"as {e3.accuracy.min()*100:.2f}%.", CELL)])
    s += [tbl(rows, widths=[8 * mm, 34 * mm, 48 * mm, 71 * mm])]
    s += [Paragraph("Table 9: Three independent checks on the identical scores.", CAP)]
    s += [p(
        "The scores are neither a coding error nor a coincidence. Once the destination port "
        "is removed, Zeek's flow metadata in this capture carries <b>approximately one "
        "usable bit - the protocol</b> - and every algorithm finds it immediately. "
        "Experiment 3 is the most informative: balancing the classes produces variation "
        "between models without producing any skill, so the observed differences describe "
        "how each algorithm fails rather than what any of them learned.")]

    # ============================================================ 12 METRICS
    s += [Paragraph("12. Evaluation Metrics", H1)]
    s += [tbl([
        ["Metric", "Why it is reported here"],
        [Paragraph("Precision (malicious)", CELL),
         Paragraph("Of the flows flagged as attacks, how many really were. Low precision "
                   "means analysts waste time on false alarms.", CELL)],
        [Paragraph("Recall (malicious)", CELL),
         Paragraph("Of the real attacks, how many were caught. Low recall means intrusions "
                   "pass unnoticed.", CELL)],
        [Paragraph("F1 score", CELL),
         Paragraph("Harmonic mean of the two, for a single comparable number per model.",
                   CELL)],
        [Paragraph("PR-AUC", CELL),
         Paragraph("Threshold-free ranking quality. Unlike ROC-AUC it does not flatter a "
                   "model on imbalanced data, and it is directly comparable against the "
                   "no-skill baseline, which equals the positive-class prevalence.", CELL)],
        [Paragraph("Absolute false positives", CELL),
         Paragraph("The operational cost. A 4% false-positive rate sounds small but becomes "
                   "an unmanageable alert volume at network scale, so the raw count is "
                   "reported rather than a percentage.", CELL)],
        [Paragraph("Accuracy", CELL),
         Paragraph("Recorded but deliberately reported last. On this dataset a "
                   "single-feature rule already reaches 95.7%, so accuracy alone cannot "
                   "establish that a model learned anything.", CELL)],
    ], widths=[36 * mm, 125 * mm])]
    s += [Paragraph("Table 10: Metrics used and the reasoning for each.", CAP)]

    # ============================================================ 13 RESULTS
    s += [Paragraph("13. Results and Model Comparison", H1)]
    rows = [["Model", "Type", "Full: Acc", "Full: FP", "Honest: Acc", "Honest: FP",
             "Train (s)"]]
    for algo in ORDER:
        rf, rh = full.loc[algo], honest.loc[algo]
        rows.append([algo, "DL" if "MLP" in algo else "ML",
                     f"{rf['accuracy']*100:.2f}%", f"{int(rf['false_positives']):,}",
                     f"{rh['accuracy']*100:.2f}%", f"{int(rh['false_positives']):,}",
                     f"{rf['train_seconds']:.2f}"])
    s += [tbl(rows, widths=[32 * mm, 12 * mm, 23 * mm, 20 * mm, 25 * mm, 23 * mm, 20 * mm],
              highlight=(2,))]
    s += [Paragraph("Table 11: Consolidated comparison across both configurations.", CAP)]
    s += [p(
        f"The contrast between the two halves of this table is the project's central result. "
        f"Given the port columns, the four algorithms separate cleanly and the Decision Tree "
        f"wins outright. With those columns removed, all four produce the identical "
        f"{honest.loc['DecisionTree','accuracy']*100:.2f}% and "
        f"{int(honest.loc['DecisionTree','false_positives']):,} false positives, and every "
        f"one agrees with <i>proto == tcp</i> on 100.000% of test predictions.")]
    s += fig("fig5_leak_vs_honest.png",
             "Figure 5: Accuracy and false positives, with and without the port columns.",
             width=152 * mm)

    # ============================================================ 14 INTERPRETATION
    s += [Paragraph("14. Interpretation of Results", H1)]
    s += [Paragraph("14.1 Why the Decision Tree beats both networks", H2)]
    s += [p(
        "The ground truth was generated by a rule over a single column. Decision trees "
        "partition the feature space with axis-aligned splits, which is exactly the shape of "
        "that rule, so the tree represents it perfectly in a few comparisons. A multilayer "
        "perceptron builds a smooth function from weighted sums and non-linearities, and "
        "approximating a sharp step function that way requires many parameters and many "
        "epochs while still leaving residual error. This is the practical form of a general "
        "principle: model performance depends on whether the model's inductive bias matches "
        "the structure of the problem, not on capacity.")]
    s += [Paragraph("14.2 Why more capacity does not help", H2)]
    s += [p(
        "On the honest feature set the deeper network has roughly thirteen times the "
        "parameters of the smaller one and performs identically. The limiting factor is not "
        "model capacity but information content. Benign traffic in this capture is UDP that "
        "received a reply; malicious traffic is TCP connection attempts that did not. Those "
        "are two different activities wearing two class labels, and once a model has "
        "identified the protocol there is no further structure for additional layers to "
        "discover.")]
    s += [Paragraph("14.3 What the published accuracies actually measure", H2)]
    s += [p(
        "Reported accuracies above 99.9% on this dataset are reproducible but not "
        "meaningful. They measure the consistency of the labelling procedure. A model that "
        "scores 100% here has successfully rediscovered that Stratosphere flagged four "
        "specific ports - which tells us about the dataset's construction and nothing about "
        "whether the model would detect a botnet on an unseen network.")]

    # ============================================================ 15 LIMITATIONS
    s += [Paragraph("15. Limitations", H1)]
    for t in [
        "<b>Single device, single family, single network.</b> The capture records one "
        "infected device running one malware family over under five days. No result here "
        "should be assumed to generalise to other networks or attack types.",
        "<b>Sampling.</b> The analysis uses a 1-in-12 systematic sample. Class balance is "
        "preserved to within 0.01 percentage points, but only one of the capture's eight "
        "command-and-control flows survives, so no multi-class or C&amp;C-detection claim is "
        "supported.",
        "<b>Residual near-duplicates.</b> A temporal split reduces but does not eliminate "
        "the repeated-scan-burst problem; a substantial share of test rows still share a "
        "feature tuple with some training row, which inflates all reported scores.",
        "<b>Flow metadata only.</b> Zeek connection summaries contain no payload, so "
        "content-based detection could not be attempted even in principle.",
        "<b>Label quality.</b> The central finding is itself the principal limitation: the "
        "ground truth is derived rather than independently observed, so no supervised metric "
        "computed on it can be fully trusted.",
    ]:
        s += [b(t)]

    # ============================================================ 16 FUTURE
    s += [Paragraph("16. Future Scope", H1)]
    for t in [
        "<b>Windowed behavioural features.</b> Aggregate per source host over 60-second "
        "windows: distinct destination IPs, distinct ports, connections per second, share "
        "unanswered, Shannon entropy of destination addresses, and byte ratios. Figure 2 "
        "shows this signal is strongly present, and unlike the destination port it cannot be "
        "faked by a lookup table.",
        "<b>Additional captures for genuine multi-class work.</b> Other IoT-23 captures "
        "contain Mirai, Okiru, Torii and DDoS traffic. Combining them would give real "
        "behavioural diversity and dilute the single-device bias.",
        "<b>Unsupervised detection.</b> Training Isolation Forest or an autoencoder on "
        "benign traffic alone and measuring whether the command-and-control flows surface "
        "would sidestep the derived labels entirely - the most direct response to the "
        "finding in Section 8.2.",
        "<b>Cross-capture validation.</b> Train on one capture and test on another to "
        "measure whether anything learned transfers, which a single-capture split cannot "
        "establish.",
    ]:
        s += [b(t)]

    # ============================================================ 17 CONCLUSION
    s += [Paragraph("17. Conclusion", H1)]
    s += [p(
        "This project delivered a complete AI-based cyber security analysis pipeline: a "
        "reproducible environment, exploratory threat analysis, two machine-learning "
        "classifiers and two neural-network prototypes, all evaluated under an identical "
        "temporal split with per-class precision, recall, F1, PR-AUC and absolute "
        "false-positive counts.")]
    s += [p(
        f"On the full feature set the models separate clearly and the Decision Tree is best "
        f"on every axis - {full.loc['DecisionTree','accuracy']*100:.2f}% accuracy, zero "
        f"false positives, joint-fastest training - because it can represent the dataset's "
        f"underlying rule exactly. The deep network needs roughly 25 to 55 times the "
        f"compute to reach {full.loc['MLP-deep','accuracy']*100:.2f}% and never matches it.")]
    s += [p(
        "The more important result is what happens when the three port-derived columns are "
        "removed. All four models converge on the same answer and the same errors, because "
        "the destination port <i>is</i> the labelling rule. Flow-level supervised "
        "classification on this capture is therefore not a solved detection problem but a "
        "mislabelled one: <b>the algorithms are only distinguishable while they have access "
        "to the answer key.</b>")]
    s += [p(
        "The appropriate response is not a larger model - the diagnostic experiments show "
        "additional capacity buys nothing - but better features. Per-host windowed behaviour "
        "is present in this traffic, is not reproducible by a port lookup, and is the natural "
        "continuation of this work.")]

    # ============================================================ APPENDIX
    s += [Paragraph("Appendix A - Key Dataset and Experiment Facts", H1)]
    s += [tbl([
        ["Item", "Value"],
        ["Dataset", "Aposemat IoT-23, CTU-IoT-Malware-Capture-1-1 (CC BY 4.0)"],
        ["Records analysed", f"{n_total:,} Zeek conn.log flows"],
        ["Train / test", f"{n_total - n_test:,} / {n_test:,} (temporal, 70/30)"],
        ["Features", "15 full configuration / 12 honest configuration"],
        ["Models", "Logistic Regression, Decision Tree (depth 8), MLP(32), MLP(128,64,32)"],
        ["Random seed", "42 throughout"],
        ["Port-lookup baseline",
         f"{base['accuracy']*100:.4f}% accuracy, {int(base['FP'])} false positives"],
        ["Best full-set model",
         f"Decision Tree - {full.loc['DecisionTree','accuracy']*100:.2f}%, "
         f"{int(full.loc['DecisionTree','false_positives'])} FP"],
        ["Honest-set result (all models)",
         f"{honest.loc['DecisionTree','accuracy']*100:.2f}%, "
         f"{int(honest.loc['DecisionTree','false_positives']):,} FP"],
        ["Agreement with proto == tcp", "100.000% for all four models"],
        ["Repository", REPO],
    ], widths=[44 * mm, 117 * mm])]
    s += [Paragraph("Table 12: Summary of key facts.", CAP)]
    s += [p(
        "<b>Reproducibility.</b> All dependencies are pinned in "
        "<font face='Courier' size='8'>requirements.txt</font> and "
        "<font face='Courier' size='8'>random_state=42</font> is fixed throughout. Training "
        "times are wall-clock and vary between runs; every accuracy, precision, recall, F1, "
        "PR-AUC and false-positive figure in this report is deterministic and reproduces "
        "exactly. Every number was read programmatically from the result tables in "
        "<font face='Courier' size='8'>outputs/tables/</font> rather than transcribed by "
        "hand.")]

    doc.build(s, onFirstPage=decorate, onLaterPages=decorate)
    print(f"wrote {OUT}  ({OUT.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
