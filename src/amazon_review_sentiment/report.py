"""Render the four-category study from aggregate CSV files only."""

import textwrap
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

INK = "#122c44"
TEAL = "#007970"
GRAY = "#475d70"
PALE = "#eaf4f2"
COLORS = ["#b24d37", "#dba642", "#078079"]
NAMES = ["Software", "Video games", "Gift cards", "Personal care"]
CATS = [
    "Digital_Software",
    "Digital_Video_Games",
    "Gift Card",
    "Personal_Care_Appliances",
]
plt.rcParams.update(
    {
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": GRAY,
        "axes.edgecolor": "#cfdae0",
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "pdf.fonttype": 42,
    }
)


def read(name):
    return pd.read_csv(Path("reports") / (name + ".csv"), index_col=0)


def text(x, y, s, size=10, color=INK, bold=False, **kw):
    fig.text(
        x / 612,
        1 - y / 792,
        s,
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        va="top",
        **kw,
    )


def para(y, s, width=101, size=10):
    text(42, y, textwrap.fill(s, width), size, GRAY, linespacing=1.43)


def box(x, y, w, h, color):
    fig.add_artist(
        Rectangle(
            (x / 612, 1 - (y + h) / 792),
            w / 612,
            h / 792,
            transform=fig.transFigure,
            color=color,
            lw=0,
        )
    )


def start(no, label, title):
    global fig
    fig = plt.figure(figsize=(8.5, 11))
    text(
        42,
        30,
        "STAT 5293    /    FALL 2026                                    " + label,
        9,
        TEAL,
        True,
    )
    box(42, 53, 528, 1.7, TEAL)
    text(42, 69, title, 22, INK, True)
    box(42, 746, 528, 1, "#c9d9df")
    text(
        42,
        757,
        "DAIZE LI     /     AMAZON US REVIEWS                                     AWS LEARNER LAB",
        8,
        GRAY,
        True,
    )
    text(535, 757, f"{no:02d} / 06", 8, TEAL, True)


def section(y, s):
    text(42, y, s, 13, TEAL, True)


def table(y, headers, rows, widths, h=23, size=9):
    assert sum(widths) == 528
    for i, row in enumerate([headers] + rows):
        yy = y + i * h
        box(42, yy, 528, h, INK if i == 0 else PALE if i % 2 else "#f5f8fa")
        x = 42
        for j, (cell, w) in enumerate(zip(row, widths)):
            text(
                x + 6 if j == 0 else x + w - 6,
                yy + (h - size) / 2 - 1,
                str(cell),
                size,
                "white" if not i else INK,
                not i,
                ha="left" if j == 0 else "right",
            )
            x += w


def axes(x, y, w, h):
    ax = fig.add_axes([x / 612, 1 - (y + h) / 792, w / 612, h / 792])
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8, length=2)
    return ax


def end(pdf):
    pdf.savefig(fig)
    plt.close(fig)


def render():
    a = read("audit").loc[CATS]
    q = read("quality").loc[CATS]
    s = read("split").loc[["train", "valid", "test"]]
    score = read("scores").sort_values("validation_macro", ascending=False)
    coverage = read("coverage").loc[CATS]
    groups = read("groups").loc[CATS]
    cm = read("matrix")
    classes = read("classes")
    v = read("verified")
    lengths = read("lengths")
    years = read("yearly")
    assert a.reviews.sum() == s.values.sum() == coverage.values.sum() == 482582
    assert score.index[0] == "Logistic", (
        "Update interpretation if model selection changes"
    )
    with PdfPages(
        "reports/STAT5293_V2_Daize_Li.pdf",
        metadata={"Title": "Predicting Amazon review sentiment", "Author": "Daize Li"},
    ) as pdf:
        start(1, "PROJECT V2     /     OVERVIEW", "Predicting Amazon review sentiment")
        text(
            42,
            111,
            "Daize Li     |     STAT 5293, Prof. Slavov     |     December 2026",
            10,
            GRAY,
        )
        for i, (label, value) in enumerate(
            [
                ("REVIEWS", "482,582"),
                ("TEST ACCURACY", "87.41%"),
                ("TEST MACRO F1", "0.7317"),
            ]
        ):
            x = 42 + i * 179
            box(x, 149, 170, 72, PALE)
            text(x + 11, 160, label, 8, TEAL, True)
            text(x + 11, 180, value, 21, INK, True)
        section(249, "How much does the text tell us?")
        para(
            275,
            "The task is to infer a three-level rating from a review headline and body. A rating of one or two stars is negative, three is neutral, and four or five is positive. Ratings serve as a proxy for sentiment. They can also reflect delivery, price or a particular transaction.",
        )
        para(
            345,
            "Class-balanced logistic regression was the strongest of five candidates on validation macro F1. On the held-out test set, its macro F1 was 0.7317, compared with 0.2865 for always predicting positive. Neutral reviews remained the hardest class, with an F1 of 0.4281.",
        )
        section(432, "I   /   Environment and project structure")
        para(
            458,
            "SageMaker JupyterLab ran the study in AWS Academy Learner Lab, us-east-1. Python 3.13 and uv isolated dependencies. The package separates ingestion, cleaning, hashing, exploratory analysis, model training, evaluation and prediction. The lockfile records the environment.",
        )
        table(
            539,
            ["Project component", "Purpose"],
            [
                [
                    "configs/ and sql/",
                    "Model settings, category list and Athena aggregates",
                ],
                [
                    "src/amazon_review_sentiment/",
                    "Reusable pipeline and report generator",
                ],
                [
                    "notebooks/ and scripts/",
                    "Result inspection and end-to-end execution",
                ],
                ["reports/", "Aggregate evidence and this report"],
                [
                    "tests/ and .github/workflows/",
                    "Fixtures, assertions and continuous integration",
                ],
            ],
            [182, 346],
            25,
        )
        para(
            705,
            "Source: Amazon US Customer Reviews, Kaggle mirror by cynthiarempel. Course references: Lectures 19, 22–23 and 24, and the STAT 5293 V2 template.",
            104,
            8.7,
        )
        end(pdf)

        start(
            2, "PART II     /     DATA ENGINEERING", "Four categories, one audit trail"
        )
        para(
            113,
            "The existing dsoaws.amazon_reviews_tsv table already held all four categories. The pipeline selected all 15 fields without filtering on body or rating. It skipped local fallback files for categories already present, so the same TSV could not enter twice.",
        )
        section(185, "Schema and example")
        table(
            213,
            ["Fields", "Meaning"],
            [
                [
                    "marketplace, customer_id, review_id",
                    "Market, reviewer and review identifiers",
                ],
                [
                    "product_id, product_parent",
                    "Listing and product family identifiers",
                ],
                ["product_title, product_category", "Product name and category"],
                [
                    "star_rating, helpful_votes, total_votes",
                    "Rating, helpful votes and votes cast",
                ],
                ["vine, verified_purchase", "Vine and purchase verification flags"],
                [
                    "review_headline, review_body, review_date",
                    "Title, free text and posted date",
                ],
            ],
            [253, 275],
            23,
        )
        para(
            391,
            "Example from Digital Software, 31 August 2015. The product was CCleaner Free [Download]. The headline was “Four Stars” and the body was “So far so good”. It was a verified purchase with four stars, labeled positive. Explicit star wording can make this task easier.",
            99,
        )
        section(463, "From S3 to partitioned Parquet")
        para(
            489,
            "Athena streamed batches of 25,000 rows through AWS SDK for pandas. The writer cast ratings and vote counts to integers, converted review dates, derived year and partitioned Parquet by product category. Glue registered the table. Athena then recounted each partition.",
        )
        table(
            563,
            ["Category", "Source rows", "Parquet rows", "Distinct IDs", "Blank bodies"],
            [
                [
                    NAMES[i],
                    f"{a.reviews.iloc[i]:,}",
                    f"{q.n.iloc[i]:,}",
                    f"{q.ids.iloc[i]:,}",
                    int(q.blanks.iloc[i]),
                ]
                for i in range(4)
            ],
            [122, 104, 107, 95, 100],
            22,
        )
        para(
            692,
            "All four counts agree. Three blank bodies were retained using their headlines. The earlier body-filtered analysis excluded these three records. No rating or date was missing.",
            102,
            9,
        )
        end(pdf)

        start(
            3,
            "PART III     /     EXPLORATORY ANALYSIS",
            "The class mix depends on the category",
        )
        para(
            113,
            "Across all reviews, 366,308 were positive (75.9%), 86,131 negative (17.8%) and 30,143 neutral (6.2%). Five stars alone accounted for 305,693 reviews. The category differences below explain why a single aggregate accuracy can be misleading.",
        )
        vals = (
            np.array([a["1"] + a["2"], a["3"], a["4"] + a["5"]]).T
            / a.reviews.values[:, None]
            * 100
        )
        ax = axes(135, 208, 420, 124)
        left = np.zeros(4)
        for j, label in enumerate(["Negative", "Neutral", "Positive"]):
            ax.barh(
                NAMES, vals[:, j], left=left, height=0.63, color=COLORS[j], label=label
            )
            for i, val in enumerate(vals[:, j]):
                if val >= 7:
                    ax.text(
                        left[i] + val / 2,
                        i,
                        f"{val:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color=INK if j == 1 else "white",
                    )
            left += vals[:, j]
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.legend(
            ncol=3, loc="lower left", bbox_to_anchor=(0, 1), frameon=False, fontsize=8
        )
        ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        section(370, "Cardinality, repetition and concentration")
        table(
            398,
            [
                "Category",
                "HLL customers",
                "HLL products",
                "Mean stars",
                "Repeated text",
            ],
            [
                [
                    NAMES[i],
                    f"{row.customers:,}",
                    f"{row.products:,}",
                    f"{sum(k * row[str(k)] for k in range(1, 6)) / row.reviews:.3f}",
                    f"{row.duplicate_text:,}",
                ]
                for i, (_, row) in enumerate(a.iterrows())
            ],
            [116, 114, 99, 84, 115],
            22,
        )
        para(
            524,
            "HyperLogLog++ at precision 14 uses 16,384 registers per sketch, with about 0.81% relative standard error. Exact grouped counts put Gift Card at 143,181 customers and 1,780 products. The HLL estimates differ by +0.65% and −0.06%. A customer may appear in several categories.",
        )
        para(
            607,
            "No review ID repeated within a category. Across the ordered stream, 39,171 rows repeated previously seen normalized text. A common short phrase can be genuine, so each distinct review ID was retained. The busiest gift card listing alone drew 28,879 reviews (19.4%).",
        )
        para(
            690,
            "Estimates come from the Python sketches. The earlier Athena approx_distinct exports use a different estimator and are retained separately for comparison.",
            103,
            9,
        )
        end(pdf)

        start(
            4,
            "PARTS III–IV     /     FEATURES AND SPLITS",
            "What changes across reviews?",
        )
        for j, (frame, title) in enumerate(
            [(years, "Review volume by year"), (lengths, "Body length in characters")]
        ):
            ax = axes(78 + j * 267, 152, 216, 123)
            for i, cat in enumerate(CATS):
                arr = frame[cat] / (1000 if j == 0 else a.loc[cat, "reviews"] / 100)
                ax.plot(
                    frame.index,
                    arr,
                    marker="o",
                    ms=2.8,
                    lw=1.6,
                    color=[TEAL, "#bf5c38", INK, "#9272b4"][i],
                    label=NAMES[i],
                )
            ax.set_title(title, fontsize=10, loc="left", weight="bold", pad=10)
            if j:
                ax.set_xticks(range(6), ["0", "100", "200", "300", "400", "500+"])
            else:
                ax.set_xticks([2000, 2005, 2010, 2015])
            ax.set_ylabel("% of category" if j else "Thousands", fontsize=8)
            ax.grid(axis="y", alpha=0.15)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(-0.22, -0.19),
            ncol=4,
            fontsize=8,
            frameon=False,
        )
        para(
            337,
            "The series ends on 31 August 2015, so the final year is incomplete. Length bins start at the displayed value, with 500+ as the open-ended last bin. Estimated median body length ranged from 108 characters for gift cards to 208 for personal care appliances.",
        )
        section(403, "Purchase verification and helpfulness")
        rows = []
        for i, cat in enumerate(CATS):
            z = v.loc[[cat]].set_index("verified_purchase")
            rows.append(
                [NAMES[i]]
                + [f"{z.loc[k, 'pos'] / z.loc[k, 'n']:.1%}" for k in ["Y", "N"]]
                + [f"{q.loc[cat, 'helpful'] / q.loc[cat, 'votes']:.1%}"]
            )
        table(
            429,
            ["Category", "Positive, verified", "Positive, other", "Helpful / votes"],
            rows,
            [122, 146, 126, 134],
            20,
        )
        para(
            541,
            "Verified video game reviews were positive about 12.6 percentage points more often. Verification is observational. Differences in products and customers could explain part of this gap.",
            100,
            9.5,
        )
        section(594, "IV   /   Reproducible full-population split")
        para(
            619,
            "The pipeline decodes HTML entities, strips tags, lowercases and normalizes whitespace. Negation is kept. BLAKE2b of the normalized headline and body, modulo 100, assigns buckets 0–69 to training, 70–84 to validation and 85–99 to testing. Identical text stays together.",
        )
        para(
            696,
            "All buckets are used. Only batch data, IDs, hashes and summary state are needed for the audit. The model stage retains the text, class, category and partition for each review.",
            103,
            9,
        )
        end(pdf)

        start(
            5,
            "PARTS V–VI     /     MODEL EVALUATION",
            "Logistic regression leads on macro F1",
        )
        para(
            112,
            "The vectorizer learns up to 35,000 word unigrams and bigrams from training data only. It uses sublinear term frequency, smoothed IDF and a minimum document frequency of four. Only text is used as input. Numeric ratings, votes and category are withheld.",
        )
        table(
            184,
            ["Partition", "Negative", "Neutral", "Positive", "Total"],
            [
                [k.title()] + [f"{int(z):,}" for z in [*row, row.sum()]]
                for k, row in s.iterrows()
            ],
            [118, 103, 103, 102, 102],
            22,
        )
        para(
            289,
            "Both Bayes models use smoothing of 0.3. Logistic regression uses balanced class weights and C = 4. LightGBM uses 24 truncated SVD components and 100 balanced trees per class. SVD may discard rare phrases that help distinguish mixed opinions.",
            101,
            9.7,
        )
        table(
            357,
            ["Model", "Valid macro F1", "Accuracy", "Macro F1", "Weighted F1"],
            [
                [{"MNB": "Multinomial NB", "Logistic": "Logistic regression"}.get(k, k)]
                + [f"{z:.4f}" for z in row]
                for k, row in score.iterrows()
            ],
            [139, 108, 90, 87, 104],
            22,
        )
        para(
            503,
            "The first metric is for validation. The other three are test metrics. Macro F1 averages the three class F1 values equally. The majority predictor gets 75.35% accuracy but fails to identify any negative or neutral reviews. Logistic regression improves macro F1 by 0.4452.",
            103,
            9.5,
        )
        section(572, "Where the selected model makes mistakes")
        table(
            599,
            ["Actual / predicted", "Negative", "Neutral", "Positive", "Class F1"],
            [
                [k.title()]
                + [f"{z:,}" for z in row]
                + [f"{classes.loc[k, 'f1-score']:.4f}"]
                for k, row in cm.iterrows()
            ],
            [144, 96, 96, 96, 96],
            20,
        )
        para(
            690,
            "Of 8,050 predicted neutral reviews, only 2,691 were neutral. The model caught 59.5% of true neutrals, but precision was 33.4%. The largest error was 3,602 positive reviews called neutral.",
            104,
            9,
        )
        end(pdf)

        start(
            6,
            "PARTS VI–IX     /     REPRODUCIBILITY",
            "Generalization and reproducibility",
        )
        table(
            116,
            ["Category", "Train", "Validation", "Test", "Test macro F1"],
            [
                [NAMES[i]]
                + [f"{int(coverage.loc[cat, k]):,}" for k in ["train", "valid", "test"]]
                + [f"{groups.loc[cat, 'macro']:.4f}"]
                for i, cat in enumerate(CATS)
            ],
            [127, 95, 98, 84, 124],
            21,
        )
        para(
            237,
            "Macro F1 ranged from 0.6970 for gift cards to 0.7364 for software. Gift cards have the most extreme class imbalance. These results measure new text within observed categories. They do not establish performance on new products, customers or future periods.",
        )
        para(
            308,
            "A useful follow-up would mask explicit star phrases and compare a product-level holdout against this grouped-text split. The current scores are descriptive. Repeat customers and products make independent-review confidence intervals questionable.",
            102,
            9.5,
        )
        section(377, "VII–IX   /   Tests, automation and version control")
        para(
            402,
            "The local tests check label boundaries, negation, hashing, TSV-to-Parquet conversion, missing and invalid inputs, duplicate handling, five prediction pipelines and class probabilities. Further checks reconcile all four populations and recompute reported metrics from the confusion matrix.",
        )
        para(
            475,
            "The original SageMaker study ran three candidates followed by two additional comparisons on the same split. The packaged runner consolidates the five models and selects by validation macro F1. The GitHub Actions workflow runs the test suite on pushes and pull requests.",
        )
        section(551, "Appendix   /   Reproduction guide")
        para(
            576,
            "The input SELECT is in reports/source.sql. The Python Parquet writer and Glue registration are in src/amazon_review_sentiment/cloud.py. See appendix/athena.sql for the table definitions and sql/ for the six aggregate queries. Results are in reports/.",
            101,
            9.5,
        )
        box(42, 645, 528, 60, PALE)
        text(54, 655, "uv run --locked pytest -q", 9, INK, True, family="monospace")
        text(54, 678, "bash scripts/run_pipeline.sh", 9, INK, True, family="monospace")
        text(
            42,
            718,
            "Dataset  /  kaggle.com/datasets/cynthiarempel/amazon-us-customer-reviews-dataset",
            8,
            TEAL,
        )
        end(pdf)


if __name__ == "__main__":
    render()
