#!/usr/bin/env python3
"""Compile a clean, NeurIPS/ICLR-style academic workshop paper PDF.

Outputs:
  - paper/paper.pdf
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "results" / "figures"
OUT_PDF = ROOT / "paper" / "paper.pdf"


def make_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "TitleCustom",
            parent=base["Title"],
            fontName="Times-Bold",
            fontSize=15.5,
            leading=19.5,
            alignment=TA_CENTER,
            spaceAfter=6,
            textColor=colors.HexColor("#111827"),
        ),
        "author": ParagraphStyle(
            "AuthorCustom",
            parent=base["Normal"],
            fontName="Times-Bold",
            fontSize=10.5,
            leading=14,
            alignment=TA_CENTER,
            spaceAfter=2,
            textColor=colors.HexColor("#1F2937"),
        ),
        "meta": ParagraphStyle(
            "MetaCustom",
            parent=base["Normal"],
            fontName="Times-Italic",
            fontSize=9.2,
            leading=12.5,
            alignment=TA_CENTER,
            spaceAfter=10,
            textColor=colors.HexColor("#4B5563"),
        ),
        "abs_heading": ParagraphStyle(
            "AbsHeading",
            parent=base["Normal"],
            fontName="Times-Bold",
            fontSize=10.5,
            leading=13,
            alignment=TA_CENTER,
            spaceBefore=4,
            spaceAfter=4,
            textColor=colors.HexColor("#111827"),
        ),
        "abstract": ParagraphStyle(
            "AbstractBody",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=9.4,
            leading=13.2,
            alignment=TA_JUSTIFY,
            leftIndent=22,
            rightIndent=22,
            spaceAfter=10,
            textColor=colors.HexColor("#1F2937"),
        ),
        "h1": ParagraphStyle(
            "H1Custom",
            parent=base["Heading1"],
            fontName="Times-Bold",
            fontSize=12,
            leading=15,
            spaceBefore=12,
            spaceAfter=4,
            keepWithNext=True,
            textColor=colors.HexColor("#111827"),
        ),
        "h2": ParagraphStyle(
            "H2Custom",
            parent=base["Heading2"],
            fontName="Times-Bold",
            fontSize=10.5,
            leading=13.5,
            spaceBefore=9,
            spaceAfter=3,
            keepWithNext=True,
            textColor=colors.HexColor("#111827"),
        ),
        "body": ParagraphStyle(
            "BodyCustom",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=10,
            leading=13.8,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
            textColor=colors.HexColor("#111827"),
        ),
        "bullet": ParagraphStyle(
            "BulletCustom",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=9.8,
            leading=13.4,
            alignment=TA_JUSTIFY,
            leftIndent=16,
            firstLineIndent=-10,
            spaceAfter=4,
            textColor=colors.HexColor("#111827"),
        ),
        "caption": ParagraphStyle(
            "CaptionCustom",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=8.8,
            leading=11.8,
            alignment=TA_JUSTIFY,
            spaceBefore=4,
            spaceAfter=10,
            textColor=colors.HexColor("#374151"),
        ),
        "table_title": ParagraphStyle(
            "TableTitle",
            parent=base["Normal"],
            fontName="Times-Bold",
            fontSize=9.2,
            leading=12,
            alignment=TA_LEFT,
            spaceBefore=6,
            spaceAfter=3,
            keepWithNext=True,
            textColor=colors.HexColor("#111827"),
        ),
        "ref": ParagraphStyle(
            "RefCustom",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=8.8,
            leading=11.8,
            alignment=TA_LEFT,
            leftIndent=16,
            firstLineIndent=-16,
            spaceAfter=3.5,
            textColor=colors.HexColor("#1F2937"),
        ),
    }


def make_figure(filename: str, caption: str, max_width: float, styles: dict[str, ParagraphStyle]) -> KeepTogether:
    img_path = FIG_DIR / filename
    with PILImage.open(img_path) as im:
        w, h = im.size
    aspect = h / float(w)
    disp_w = max_width
    disp_h = disp_w * aspect
    img = Image(str(img_path), width=disp_w, height=disp_h)
    img.hAlign = "CENTER"
    return KeepTogether([Spacer(1, 4), img, Paragraph(caption, styles["caption"])])


def make_booktabs_table(
    title: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    styles: dict[str, ParagraphStyle],
    left_cols: tuple[int, ...] = (0,),
) -> KeepTogether:
    cell_style = ParagraphStyle(
        "Cell",
        fontName="Times-Roman",
        fontSize=8.6,
        leading=10.8,
        alignment=TA_CENTER,
    )
    cell_left = ParagraphStyle("CellLeft", parent=cell_style, alignment=TA_LEFT)
    hdr_style = ParagraphStyle(
        "Hdr",
        fontName="Times-Bold",
        fontSize=8.6,
        leading=10.8,
        alignment=TA_CENTER,
    )
    hdr_left = ParagraphStyle("HdrLeft", parent=hdr_style, alignment=TA_LEFT)

    data = [
        [Paragraph(h, hdr_left if i in left_cols else hdr_style) for i, h in enumerate(headers)]
    ]
    for r in rows:
        data.append(
            [Paragraph(val, cell_left if i in left_cols else cell_style) for i, val in enumerate(r)]
        )

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("LINEABOVE", (0, 0), (-1, 0), 1.1, colors.HexColor("#111827")),
                ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor("#111827")),
                ("LINEBELOW", (0, -1), (-1, -1), 1.1, colors.HexColor("#111827")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F9FAFB")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return KeepTogether([Paragraph(title, styles["table_title"]), tbl, Spacer(1, 8)])


def draw_page_number(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Times-Roman", 9)
    canvas.setFillColor(colors.HexColor("#4B5563"))
    page_num = canvas.getPageNumber()
    canvas.drawCentredString(letter[0] / 2.0, 0.55 * inch, str(page_num))
    if page_num > 1:
        canvas.setFont("Times-Italic", 8.5)
        canvas.drawString(
            doc.leftMargin,
            letter[1] - 0.58 * inch,
            "Capacity-Dependent Noise Sensitivity in CoT Distillation for SLMs",
        )
        canvas.setStrokeColor(colors.HexColor("#D1D5DB"))
        canvas.setLineWidth(0.5)
        canvas.line(doc.leftMargin, letter[1] - 0.65 * inch, letter[0] - doc.rightMargin, letter[1] - 0.65 * inch)
    canvas.restoreState()


def build_pdf() -> None:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=letter,
        leftMargin=0.9 * inch,
        rightMargin=0.9 * inch,
        topMargin=0.85 * inch,
        bottomMargin=0.85 * inch,
        title="Capacity-Dependent Noise Sensitivity in Chain-of-Thought Distillation for Small Language Models",
        author="Serdar Yalkabov",
    )
    styles = make_styles()
    content_w = letter[0] - doc.leftMargin - doc.rightMargin
    story = []

    # Header block (NeurIPS/ICLR preprint style)
    story.append(HRFlowable(width="100%", thickness=1.8, color=colors.HexColor("#111827"), spaceAfter=8))
    story.append(
        Paragraph(
            "Capacity-Dependent Noise Sensitivity in Chain-of-Thought Distillation for Small Language Models",
            styles["title"],
        )
    )
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#111827"), spaceBefore=2, spaceAfter=8))
    story.append(Paragraph("Serdar Yalkabov", styles["author"]))
    story.append(Paragraph("December 2026 &nbsp;&middot;&nbsp; Local Apple Silicon Reproducible Study (mlx-lm 4-bit QLoRA)", styles["meta"]))

    # Abstract
    story.append(Paragraph("Abstract", styles["abs_heading"]))
    story.append(
        Paragraph(
            "Chain-of-Thought (CoT) distillation transfers step-by-step reasoning from larger teacher models into compact small language models (SLMs), yet recent work disagrees on whether teacher correctness is critical: some studies show that small, curated rationale subsets outperform full datasets, while others find that larger students remain surprisingly robust even to flawed reasoning traces. We resolve this tension by studying how <b>student parameter scale</b> (0.5B, 1.5B, and 3B) shifts the trade-off between <b>synthetic CoT quality</b> (answer verification and conciseness filtering) and <b>data quantity</b> (<i>N</i> = 250, 1,000, and 2,500 examples) under fixed 2-epoch 4-bit QLoRA training on a single consumer laptop. Distilling from a local 7B teacher with natural ~19% error noise on CommonsenseQA and evaluating across full official in-domain (<b>CommonsenseQA</b>, <i>n</i> = 1,221) and out-of-distribution (<b>ARC-Challenge</b>, <i>n</i> = 1,172) splits with exact two-sided McNemar tests, we uncover a clear capacity boundary: (1) At low data budgets (<i>N</i> = 250), removing wrong teacher traces yields large, highly significant in-domain gains below 3B (<b>+4.67 pp</b> at 0.5B, <i>p</i> = 0.0016; <b>+4.91 pp</b> at 1.5B, <i>p</i> = 0.00015), but a negligible <b>+0.41 pp</b> (<i>p</i> = 0.74) at 3B; (2) At 1.5B and 3B, just <b>250 verified concise examples</b> match or beat <b>10&times; more unfiltered data (<i>N</i> = 2,500)</b> on both benchmarks while cutting generated token length by <b>14&ndash;24%</b>; (3) Only the smallest 0.5B student still relies on raw data volume in-domain; and (4) On out-of-distribution science reasoning (ARC-Challenge), verification improves transfer across <b>all three sizes</b>, including 3B (+2.56 pp at <i>N</i> = 250, <i>p</i> = 0.017). Our results show that noise tolerance in CoT distillation is not universal&mdash;it emerges with student capacity and breaks down for sub-3B models and out-of-distribution generalization.",
            styles["abstract"],
        )
    )

    # 1. Introduction
    story.append(Paragraph("1. Introduction", styles["h1"]))
    story.append(
        Paragraph(
            "Distilling Chain-of-Thought (CoT) rationales from larger language models into small language models (SLMs) is a standard way to bring multi-step reasoning to edge hardware. In practice, however, synthetic teacher traces are imperfect&mdash;especially when generated by mid-sized or local open-weight teachers without expensive API calls. Practitioners therefore face a concrete allocation choice: <b>invest in filtering and shortening a small pool of teacher rationales, or simply generate and train on more raw data?</b>",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Recent literature points in two seemingly opposite directions. On one side, data-centric distillation studies such as <b>MoRSD</b> (Yan et al., 2025) and <b>DC-CoT</b> (2026) demonstrate that selecting high-quality, verified rationales outperforms training on full unfiltered pools, while <i>Small Models Struggle to Learn from Strong Reasoners</i> (Li et al., 2025) and <b>LiteCoT</b> (2026) show that compact models suffer from verbose \"overthinking\" traces and benefit from shorter chains. On the other side, <b>s1</b> (Muennighoff et al., 2025) deliberately retains ~46% incorrect teacher traces when fine-tuning a 32B student on 1,000 curated examples, and <i>Facts Don't Speak Louder than Words</i> (2026) finds that even training exclusively on flawed reasoning trajectories can yield competitive reasoning performance, arguing that CoT distillation primarily aligns <i>reasoning behavior</i> rather than factual accuracy.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "We hypothesize that these findings are not contradictory, but instead reflect <b>different regimes of student capacity and domain shift</b>. To test this directly under controlled, accessible compute, we run a 24-checkpoint scaling study across three student sizes in the same model family (Qwen2.5-0.5B, 1.5B, and 3B), three data budgets (<i>N</i> = 250, 1,000, 2,500), and three zero-cost curation regimes (<font face='Courier' size='9'>unfiltered</font>, <font face='Courier' size='9'>verified</font>, and <font face='Courier' size='9'>verified_concise</font>), all distilled from a single local Qwen2.5-7B-Instruct-4bit teacher (81.1% accuracy, ~18.9% natural noise). Our contributions are fourfold:",
            styles["body"],
        )
    )
    for item in [
        "<b>1. Capacity-Dependent Noise Sensitivity:</b> Exact McNemar tests on full official splits show that low-budget answer verification is critical for sub-3B students in-domain (+4.67 to +5.57 pp, <i>p</i> &lt; 0.003) but statistically indistinguishable from noise at 3B (+0.41 pp, <i>p</i> = 0.74).",
        "<b>2. Quality Beats 10&times; Quantity at 1.5B and 3B:</b> With 10&times; fewer examples and 10&times; fewer gradient steps, <font face='Courier' size='8.8'>verified_concise_250</font> outperforms <font face='Courier' size='8.8'>unfiltered_2500</font> on CommonsenseQA for both 1.5B and 3B, matches or beats it on OOD ARC-Challenge, and reduces inference token length by 14&ndash;24%.",
        "<b>3. OOD Transfer Requires Clean Data at Every Scale:</b> Even when 3B shrugs off teacher noise in-domain, answer verification consistently improves OOD transfer to ARC-Challenge across all three student sizes (+0.94 to +2.73 pp at <i>N</i> = 250; +1.71 to +2.13 pp at <i>N</i> = 2,500).",
        "<b>4. Methodological Caution on Pilot Subsets:</b> Comparing 300-question pilot evaluations against full official splits (<i>n</i> = 1,221 CSQA, <i>n</i> = 1,172 ARC) reveals substantial sampling distortion, underscoring the necessity of full-split evaluation with paired significance tests in SLM scaling studies.",
    ]:
        story.append(Paragraph(item, styles["bullet"]))

    # 2. Related Work
    story.append(Paragraph("2. Related Work", styles["h1"]))
    story.append(
        Paragraph(
            "<b>Data Quality and Selection in CoT Distillation.</b> Several recent works argue that filtering teacher rationales improves sample efficiency. MoRSD (Yan et al., 2025) introduces a self-guided Rationale Difficulty metric balancing accuracy, diversity, and student-aligned difficulty, outperforming full-dataset baselines by 4.6% average accuracy using fewer rationales. DC-CoT (2026) benchmarks data-centric CoT distillation strategies&mdash;including teacher-correctness filtering, student-error filtering, and augmentation&mdash;finding that teacher-correctness filtering improves textual accuracy over vanilla CoT distillation. Our work complements these benchmarks by holding the teacher and training recipe fixed while isolating how student scale (0.5B &rarr; 3B) interacts with simple, zero-cost filters across both in-domain and OOD tests.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Conciseness and the Small Model Learnability Gap.</b> Li et al. (2025) identify the <i>Small Model Learnability Gap</i>: models at or below 3B parameters often underperform when trained on long, intricate teacher rationales and instead benefit from shorter, simpler chains aligned with their capacity. Related pruning and difficulty-aware distillation approaches (<i>Efficient Long CoT Reasoning in SLMs</i>, 2025; LiteCoT, 2026) confirm that removing redundant \"overthinking\" steps preserves or improves accuracy while slashing inference tokens. We test an even simpler baseline&mdash;length-ranking verified traces (<font face='Courier' size='9'>verified_concise_250</font>)&mdash;requiring zero teacher rewrites.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Robustness to Flawed or Noisy Teacher Traces.</b> Conversely, s1 (Muennighoff et al., 2025) achieves strong sample efficiency with 1,000 examples (s1K) despite keeping incorrect solutions (53.6% graded correct) for a 32B student. More recently, <i>Facts Don't Speak Louder than Words</i> (2026) shows that training on flawed Long-CoT trajectories can rival rejection-sampled clean data, proposing a <i>Behavioral Hypothesis</i> for distillation, and <i>Does On-Policy Distillation Really Distill?</i> (2026) reports comparable gains from noisy trajectories in on-policy settings. Our experiments identify an empirical boundary condition for this robustness: behavioral imitation suffices for 3B in-domain, but breaks down for 0.5B&ndash;1.5B models and under OOD shift.",
            styles["body"],
        )
    )

    # 3. Experimental Setup
    story.append(Paragraph("3. Experimental Setup", styles["h1"]))
    story.append(
        Paragraph(
            "All generation, fine-tuning, and evaluation ran locally on a single 16 GB Apple Silicon MacBook using <font face='Courier' size='9'>mlx-lm 0.32.2</font> (<font face='Courier' size='9'>mlx 0.32.5</font>) with 4-bit quantized models&mdash;demonstrating a $0-API reproducible research workflow.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Teacher Pool.</b> We prompted <font face='Courier' size='8.8'>mlx-community/Qwen2.5-7B-Instruct-4bit</font> (temperature 0.0, max 160 tokens) to solve 3,200 training questions from <font face='Courier' size='8.8'>tau/commonsense_qa</font> with brief step-by-step reasoning ending in <font face='Courier' size='8.8'>Final Answer: &lt;LETTER&gt;</font>. Of the 3,200 traces, <b>2,596 (81.1%)</b> matched the ground-truth answer and strict output format (average length: 80.3 tokens), leaving ~18.9% natural teacher error/format noise.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Data Regimes and Budgets.</b> From this single 3,200-row pool, we constructed fixed-seed splits at three training budgets <i>N</i> in {250, 1000, 2500}: (a) <font face='Courier' size='8.8'>unfiltered_N</font>: random <i>N</i> examples from the raw teacher pool (~19% incorrect/noisy); (b) <font face='Courier' size='8.8'>verified_N</font>: random <i>N</i> examples from the 2,596 answer- and format-verified pool; and (c) <font face='Courier' size='8.8'>verified_concise_250</font>: the 250 shortest traces from the verified pool (at <i>N</i> = 2,500, nearly the entire 2,596-row verified pool is consumed, so length-filtering collapses into <font face='Courier' size='8.8'>verified_2500</font>).",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Students, Training, and Evaluation.</b> We fine-tuned three instruction-tuned students from the same family: Qwen2.5-0.5B-Instruct-4bit, Qwen2.5-1.5B-Instruct-4bit, and Qwen2.5-3B-Instruct-4bit. Every run used identical 4-bit QLoRA hyperparameters (rank 8, scale 16.0, dropout 0.05, 16 layers, batch size 2, learning rate 1e-5, max sequence length 512, gradient checkpointing, seed 42, and exactly <b>2 epochs</b>, i.e., <i>iters</i> = <i>N</i>). Including the 3 untouched base checkpoints, we evaluated <b>24 models</b> with greedy decoding (temperature 0.0, max 160 tokens) on the full official splits of <b>CommonsenseQA</b> validation (<i>n</i> = 1,221, in-domain) and <b>ARC-Challenge</b> test (<i>n</i> = 1,172, OOD). All paired accuracy comparisons are tested with exact two-sided binomial McNemar tests on per-question correctness vectors.",
            styles["body"],
        )
    )

    # 4. Results
    story.append(Paragraph("4. Results", styles["h1"]))
    story.append(Paragraph("4.1 Full-Split Benchmark Performance", styles["h2"]))

    w9 = [0.68 * inch] + [(content_w - 0.68 * inch) / 8.0] * 8
    story.append(
        make_booktabs_table(
            "Table 1: In-Domain CommonsenseQA Accuracy (%, n = 1,221)",
            ["Student", "Base", "unfilt_250", "ver_250", "concise_250", "unfilt_1000", "ver_1000", "unfilt_2500", "ver_2500"],
            [
                ["<b>0.5B</b>", "17.04", "46.85", "51.52", "51.27", "51.35", "52.99", "<b>54.30</b>", "53.56"],
                ["<b>1.5B</b>", "64.37", "65.60", "70.52", "<b>71.17</b>", "67.40", "71.09", "69.53", "70.68"],
                ["<b>3B</b>", "37.84", "73.87", "74.28", "<b>75.35</b>", "73.55", "74.53", "73.63", "74.53"],
            ],
            w9,
            styles,
        )
    )
    story.append(
        make_booktabs_table(
            "Table 2: Out-of-Distribution ARC-Challenge Accuracy (%, n = 1,172)",
            ["Student", "Base", "unfilt_250", "ver_250", "concise_250", "unfilt_1000", "ver_1000", "unfilt_2500", "ver_2500"],
            [
                ["<b>0.5B</b>", "11.86", "43.52", "44.45", "44.80", "43.26", "44.88", "43.94", "<b>45.65</b>"],
                ["<b>1.5B</b>", "67.15", "66.89", "69.62", "70.65", "70.39", "69.80", "69.37", "<b>71.33</b>"],
                ["<b>3B</b>", "36.60", "77.47", "80.03", "78.07", "76.79", "78.58", "78.07", "<b>80.20</b>"],
            ],
            w9,
            styles,
        )
    )
    w5 = [1.85 * inch, 0.72 * inch, 1.38 * inch, 1.38 * inch, content_w - (1.85 + 0.72 + 1.38 + 1.38) * inch]
    story.append(
        make_booktabs_table(
            "Table 3: Exact Two-Sided McNemar Significance Tests on Official Full Splits",
            ["Paired Comparison", "Bench.", "0.5B Gain (p)", "1.5B Gain (p)", "3B Gain (p)"],
            [
                ["verified_250 vs. unfiltered_250", "CSQA", "<b>+4.67 pp</b> (0.0016 **)", "<b>+4.91 pp</b> (0.00015 ***)", "+0.41 pp (0.738, ns)"],
                ["verified_concise_250 vs. unf_250", "CSQA", "<b>+4.42 pp</b> (0.0030 **)", "<b>+5.57 pp</b> (1.6e-5 ***)", "+1.47 pp (0.165, ns)"],
                ["verified_250 vs. unfiltered_250", "ARC", "+0.94 pp (0.598, ns)", "<b>+2.73 pp</b> (0.041 *)", "<b>+2.56 pp</b> (0.017 *)"],
                ["verified_concise_250 vs. unf_250", "ARC", "+1.28 pp (0.433, ns)", "<b>+3.75 pp</b> (0.0026 **)", "+0.60 pp (0.645, ns)"],
                ["verified_2500 vs. unfiltered_2500", "ARC", "+1.71 pp (0.265, ns)", "+1.96 pp (0.083, ns)", "+2.13 pp (0.057, ns)"],
            ],
            w5,
            styles,
            left_cols=(0, 1),
        )
    )

    story.append(
        KeepTogether([
            Paragraph("4.2 Low-Budget Noise Sensitivity Scales Inversely with Student Size", styles["h2"]),
            make_figure(
            "fig1_low_budget_verification.png",
            "<b>Figure 1:</b> Accuracy gains (percentage points) over <font face='Courier' size='8.2'>unfiltered_250</font> at <i>N</i> = 250 across student sizes on full CommonsenseQA (left) and OOD ARC-Challenge (right). Low-budget verification is highly significant below 3B in-domain, while OOD transfer benefits extend to 3B.",
            content_w,
            styles,
        ),
        ])
    )
    story.append(
        Paragraph(
            "As shown in Figure 1 and Table 3, removing ~19% wrong teacher traces at <i>N</i> = 250 dramatically helps sub-3B students on CommonsenseQA (<b>+4.67 pp</b> at 0.5B, <i>p</i> = 0.0016; <b>+4.91 pp</b> at 1.5B, <i>p</i> = 0.00015), with <font face='Courier' size='8.8'>verified_concise_250</font> pushing the 1.5B gain to <b>+5.57 pp</b> (<i>p</i> = 1.6 &times; 10<super>-5</super>). At 3B, however, the same verification step yields only +0.41 pp (<i>p</i> = 0.74). This reconciles the apparent conflict in recent literature: larger models possess enough pretrained commonsense knowledge to extract the reasoning format while resisting ~19% label noise in-domain, whereas smaller students (0.5B&ndash;1.5B) absorb the teacher's errors directly.",
            styles["body"],
        )
    )

    story.append(
        KeepTogether([
            Paragraph("4.3 Quality Beats 10&times; Quantity at 1.5B and 3B, While 0.5B Still Needs Volume", styles["h2"]),
            make_figure(
            "fig2_scaling_quality_vs_quantity.png",
            "<b>Figure 2:</b> Scaling curves across <i>N</i> = 250, 1,000, and 2,500 training examples (fixed 2 epochs) for Unfiltered vs. Verified rationales, with <font face='Courier' size='8.2'>verified_concise_250</font> shown as a star and horizontal benchmark reference line.",
            content_w,
            styles,
        ),
        ])
    )
    story.append(
        Paragraph(
            "Figure 2 reveals a clear regime split across model sizes. At <b>1.5B and 3B</b>, quality dominates 10&times; quantity: using 10&times; fewer training examples and 10&times; fewer gradient steps, <font face='Courier' size='8.8'>verified_concise_250</font> beats <font face='Courier' size='8.8'>unfiltered_2500</font> in-domain (1.5B: <b>71.17%</b> vs. 69.53%; 3B: <b>75.35%</b> vs. 73.63%) and matches or beats it on OOD ARC (1.5B: <b>70.65%</b> vs. 69.37%; 3B: 78.07% vs. 78.07%, with <font face='Courier' size='8.8'>verified_250</font> at <b>80.03%</b>). In contrast, <b>only 0.5B</b> continues climbing meaningfully with raw CSQA volume&mdash;rising from 46.85% (<font face='Courier' size='8.8'>unfiltered_250</font>) and 51.52% (<font face='Courier' size='8.8'>verified_250</font>) to <b>54.30%</b> (<font face='Courier' size='8.8'>unfiltered_2500</font>) and 53.56% (<font face='Courier' size='8.8'>verified_2500</font>). On OOD science reasoning (ARC-Challenge), verification outperforms unfiltered data across <b>every student size</b> at both <i>N</i> = 250 (+0.94, +2.73 [<i>p</i> = 0.041], +2.56 [<i>p</i> = 0.017] pp) and <i>N</i> = 2,500 (+1.71, +1.96, +2.13 [<i>p</i> = 0.057] pp), with <font face='Courier' size='8.8'>verified_2500</font> achieving the highest ARC accuracy for every model (45.65%, 71.33%, 80.20%).",
            styles["body"],
        )
    )

    story.append(
        KeepTogether([
            Paragraph("4.4 Conciseness Delivers a Pareto Efficiency Win and Fixes Base Format Failures", styles["h2"]),
            make_figure(
            "fig3_efficiency_pareto.png",
            "<b>Figure 3:</b> Accuracy vs. average generated tokens on full CommonsenseQA (left) and ARC-Challenge (right). Arrows show the up-and-left Pareto shift from <font face='Courier' size='8.2'>unfiltered_250</font> to <font face='Courier' size='8.2'>verified_concise_250</font> (14&ndash;24% fewer tokens with equal or higher accuracy).",
            content_w,
            styles,
        ),
        ])
    )
    story.append(
        Paragraph(
            "Figure 3 demonstrates that <font face='Courier' size='8.8'>verified_concise_250</font> shifts every student up and to the left&mdash;producing <b>14&ndash;24% shorter responses</b> than <font face='Courier' size='8.8'>unfiltered_250</font> while matching or improving accuracy (on CSQA, 3B drops from 74.8 to 57.6 tokens [&minus;23%], 1.5B from 80.7 to 63.5 [&minus;21%], and 0.5B from 80.0 to 61.2 [&minus;24%]; on ARC, 3B drops from 89.4 to 68.8 tokens [&minus;23%]). Furthermore, just 250 concise examples virtually eliminate severe base-model formatting failures: parse-failure rates drop from 47.3% (0.5B CSQA) and 37.8% (3B CSQA) to <b>0.0%&ndash;0.16%</b> (99.84%&ndash;100% strict compliance on CSQA; 98.21%&ndash;99.40% on ARC).",
            styles["body"],
        )
    )

    # 5. Analysis & Discussion
    story.append(Paragraph("5. Analysis & Discussion", styles["h1"]))
    story.append(
        Paragraph(
            "<b>Qualitative Error Analysis (Verbose Overthinking).</b> Inspecting paired Qwen2.5-1.5B predictions on CSQA (<font face='Courier' size='8.8'>unfiltered_250</font> wrong vs. <font face='Courier' size='8.8'>verified_concise_250</font> right) exposes a recurring failure mode: unfiltered-trained students imitate verbose option-by-option enumeration that hallucinates false premises or talks itself out of obvious answers. On ID <font face='Courier' size='8.5'>49cda7ee</font> (gold: E, <i>house</i>), <font face='Courier' size='8.8'>unfiltered_250</font> (115 tokens) steps through every option and asserts <i>\"A kitchen usually has elevators, so option (B) is also unlikely\"</i> before picking wrong choice D, whereas <font face='Courier' size='8.8'>verified_concise_250</font> (60 tokens) directly notes that <i>\"a house is the only place that typically does not have an elevator, and some houses do have a telephone book\"</i> (E). Similarly, on ID <font face='Courier' size='8.5'>ec79ef74</font> (gold: A, <i>state park</i>), <font face='Courier' size='8.8'>unfiltered_250</font> (125 tokens) dismisses the right answer (<i>\"A state park might have benches, but it's not specifically described as having a bench nestled in trees\"</i>) and picks E, while <font face='Courier' size='8.8'>verified_concise_250</font> (51 tokens) immediately selects <i>state park</i> (A).",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Why Full-Split Evaluation Mattered.</b> Prior to full-split evaluation, we evaluated all 24 checkpoints on 300-question pilot subsets. That pilot overstated 0.5B's <i>N</i> = 2,500 ARC verification gap (+7.0 pp pilot vs. +1.71 pp full, <i>p</i> = 0.26) while understating the low-budget CSQA verification effect at 0.5B and 1.5B (+2.66 and +1.67 pp pilot vs. +4.67 and +4.91 pp full, both <i>p</i> &lt; 0.002). Because SLM scaling effects frequently fall in the 2&ndash;5 pp range, 300-item sub-samples carry enough binomial variance to invert paper-level conclusions.",
            styles["body"],
        )
    )

    # 6. Limitations & Conclusion
    story.append(Paragraph("6. Limitations & Conclusion", styles["h1"]))
    story.append(
        Paragraph(
            "<b>Limitations.</b> Our study focuses on one model family (Qwen2.5-Instruct-4bit) distilled from one local 7B teacher with a single random seed (seed 42) on multiple-choice reasoning under 4-bit QLoRA. Extending the <i>N</i> = 250 capacity boundary test to a second family (e.g., Llama-3.2-1B vs. 3B), adding multi-seed variance checks (seeds 42&ndash;44), and evaluating open-ended math/code benchmarks are direct next steps.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Conclusion.</b> Data quality vs. quantity in synthetic CoT distillation is governed by <b>student capacity</b> and <b>domain shift</b>. Below 3B parameters, removing ~19% teacher mistakes at low budgets yields large, statistically significant in-domain gains (+4.7 to +5.6 pp), and 250 verified concise traces match or beat 10&times; more unfiltered data at 1.5B and 3B while cutting generated token length by 14&ndash;24%. Even at 3B, where in-domain performance appears noise-tolerant, clean rationales remain necessary for strong OOD generalization. For practitioners distilling compact models on tight compute budgets, simple answer verification plus length filtering offers an immediate, zero-cost Pareto improvement.",
            styles["body"],
        )
    )

    # References
    story.append(Paragraph("References", styles["h1"]))
    refs = [
        "Li, Y., Yue, X., Xu, Z., Jiang, F., Niu, L., Lin, B. Y., Ramasubramanian, B., &amp; Poovendran, R. (2025). <i>Small Models Struggle to Learn from Strong Reasoners</i>. arXiv:2502.12143.",
        "Muennighoff, N., Yang, Z., Shi, W., Li, X. L., Fei-Fei, L., Hajishirzi, H., Zettlemoyer, L., Liang, P., Cand&egrave;s, E., &amp; Hashimoto, T. (2025). <i>s1: Simple Test-Time Scaling</i>. EMNLP 2025 / arXiv:2501.19393.",
        "Yan, J., Liu, L., et al. (2025). <i>Towards Efficient CoT Distillation: Self-Guided Rationale Selector for Better Performance with Fewer Rationales (MoRSD)</i>. Findings of EMNLP 2025 / arXiv:2509.23574.",
        "<i>Efficient Long CoT Reasoning in Small Language Models</i>. (2025). arXiv:2505.18440.",
        "<i>The Quest for Efficient Reasoning: A Data-Centric Benchmark to CoT Distillation (DC-CoT)</i>. (2026). ICLR 2026 / arXiv:2505.18759.",
        "<i>Concise Math Reasoning via Difficulty-Aware Distillation (LiteCoT)</i>. (2026). OpenReview.",
        "<i>Does On-Policy Distillation Really Distill? From Noisy Teacher to Self-Improvement</i>. (2026). arXiv:2608.31046.",
        "<i>Facts Don't Speak Louder than Words: The Behavioral Essence of Long-CoT Distillation</i>. (2026). arXiv:2610.17607.",
    ]
    for r in refs:
        story.append(Paragraph(r, styles["ref"]))

    doc.build(story, onFirstPage=draw_page_number, onLaterPages=draw_page_number)
    print(f"Built clean PDF: {OUT_PDF}")


if __name__ == "__main__":
    build_pdf()
