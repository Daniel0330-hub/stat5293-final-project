"""Render the five-category study from aggregate CSV files only."""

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
NAMES = ["Software", "Video games", "Gift cards", "Personal care", "PC"]
CATS = [
    "Digital_Software",
    "Digital_Video_Games",
    "Gift Card",
    "Personal_Care_Appliances",
    "PC",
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
    cloud = read("athena/five_counts").loc[CATS]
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
    assert a.reviews.sum() == s.values.sum() == coverage.values.sum() == 7391136
    matched = read("comparison").loc["Original four pooled"]
    best = score.iloc[0]
    name = score.index[0]
    with PdfPages(
        "reports/STAT5293_V2_Daize_Li.pdf",
        metadata={"Title": "Amazon review sentiment with PC", "Author": "Daize Li"},
    ) as pdf:
        start(
            1, "PROJECT V2     /     PC REVISION", "Predicting Amazon review sentiment"
        )
        text(
            42,
            111,
            "Daize Li     |     STAT 5293, Prof. Slavov     |     16 December 2026",
            10,
            GRAY,
        )
        for i, (label, value) in enumerate(
            [
                ("REVIEWS", "7,391,136"),
                ("TEST ACCURACY", f"{best.accuracy:.2%}"),
                ("TEST MACRO F1", f"{best.macro:.4f}"),
            ]
        ):
            x = 42 + i * 179
            box(x, 149, 170, 72, PALE)
            text(x + 11, 160, label, 8, TEAL, True)
            text(x + 11, 180, value, 21, INK, True)
        section(249, "What changed when PC was added?")
        para(
            275,
            "The PC file contributes 6,908,554 reviews, or 93.5% of the revised population. All 482,582 reviews from the original four categories remain. The six models below were fit again on the combined training set. The final test set contains 1,094,451 reviews.",
        )
        para(
            345,
            f"{name} had the highest validation macro F1. Its test macro F1 was {best.macro:.4f} overall and {groups.loc['PC', 'macro']:.4f} on PC. The original four categories provide a separate check on whether the high-volume category masks weaker results elsewhere.",
        )
        section(432, "I   /   Environment and target")
        para(
            458,
            "The headline and body predict a three-level rating. One or two stars are negative, three neutral and four or five positive. Ratings are an imperfect proxy for sentiment. A complaint can coexist with a favorable overall rating.",
        )
        table(
            536,
            ["Stage", "Execution and evidence"],
            [
                [
                    "Cloud data engineering",
                    "AWS Learner Lab, S3, Glue and Athena in us-east-1",
                ],
                ["Full-data model rerun", "Local Python 3.13, uv, PyArrow and DuckDB"],
                [
                    "Text classification",
                    "scikit-learn and LightGBM, disk-backed sparse matrices",
                ],
                [
                    "Evaluation",
                    "Validation macro F1, test scores and category breakdown",
                ],
                ["Reproduction", "Source, notebooks, tests and GitHub Actions"],
            ],
            [170, 358],
            24,
        )
        para(
            702,
            "Source: Amazon US Customer Reviews, Kaggle mirror by cynthiarempel. Course materials: STAT 5293 V2 template and Lectures 19, 22–23 and 24.",
            104,
            8.8,
        )
        end(pdf)
        start(
            2, "PART II     /     DATA ENGINEERING", "Five categories, one audit trail"
        )
        para(
            113,
            "The 3,648,888,910-byte PC file matched the local file by SHA-256. Athena table dsoaws.stat5293_five_1216 combines PC and the four original categories. Counts by category and star rating match the local Parquet analysis.",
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
            "The AWS revision keeps the original four-category Parquet dataset intact and adds a separate PC source. Locally, 12 MB blocks are read at line boundaries, validated against the 15 fields, typed and written to category partitions for training.",
        )
        table(
            553,
            ["Category", "Source rows", "Parquet rows", "Distinct IDs", "Blank bodies"],
            [
                [
                    NAMES[i],
                    f"{cloud.reviews.iloc[i]:,}",
                    f"{q.n.iloc[i]:,}",
                    f"{q.ids.iloc[i]:,}",
                    int(q.blanks.iloc[i]),
                ]
                for i in range(5)
            ],
            [122, 104, 107, 95, 100],
            22,
        )
        para(
            698,
            "All five counts agree. The 193 missing bodies and six missing headlines did not overlap. All reviews had usable text, valid ratings, dates and unique review IDs.",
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
            "Across all reviews, 5,641,686 were positive (76.3%), 1,205,511 negative (16.3%) and 543,939 neutral (7.4%). PC alone supplied 4,106,866 five-star reviews. The rare neutral class receives the same weight as each other class in macro F1.",
        )
        vals = (
            np.array([a["1"] + a["2"], a["3"], a["4"] + a["5"]]).T
            / a.reviews.values[:, None]
            * 100
        )
        ax = axes(135, 208, 420, 124)
        left = np.zeros(5)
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
                    f"{int(row.customers):,}",
                    f"{int(row.products):,}",
                    f"{sum(k * row[str(k)] for k in range(1, 6)) / row.reviews:.3f}",
                    f"{int(row.duplicate_text):,}",
                ]
                for i, (_, row) in enumerate(a.iterrows())
            ],
            [116, 114, 99, 84, 115],
            22,
        )
        para(
            551,
            "DuckDB HyperLogLog estimates are checked against exact grouped counts. For PC, there were 4,056,329 customers and 441,964 products. The estimates were 1.3% and 4.3% lower, respectively. Customers can review more than one category.",
        )
        para(
            628,
            "Within PC, 475,577 reviews repeated a normalized headline and body already observed. These are distinct review IDs. Identical wording stays together in one split to limit leakage. Some 2,885,386 PC customers wrote just one review, while one wrote 458.",
        )
        end(pdf)
        start(
            4,
            "PARTS III–IV     /     FEATURES AND SPLITS",
            "How do the categories differ?",
        )
        for j, (frame, title) in enumerate(
            [
                (years, "Volume by year, log scale"),
                (lengths, "Body length in characters"),
            ]
        ):
            ax = axes(78 + j * 267, 152, 216, 123)
            for i, cat in enumerate(CATS):
                arr = (
                    frame[cat].replace(0, np.nan)
                    if not j
                    else frame[cat] * 100 / a.loc[cat, "reviews"]
                )
                ax.plot(
                    frame.index,
                    arr,
                    marker="o",
                    ms=2.6,
                    lw=1.5,
                    color=[TEAL, "#bf5c38", INK, "#9272b4", "#c38c0a"][i],
                    label=NAMES[i],
                )
            ax.set_title(title, fontsize=10, loc="left", weight="bold", pad=10)
            if j:
                ax.set_xticks(range(6), ["0", "100", "200", "300", "400", "500+"])
            else:
                ax.set_yscale("log")
                ax.set_xticks([2000, 2005, 2010, 2015])
            ax.set_ylabel("% of category" if j else "Review count", fontsize=8)
            ax.grid(axis="y", alpha=0.15)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(-0.22, -0.19),
            ncol=5,
            fontsize=8,
            frameon=False,
        )
        para(
            337,
            "PC volume reached 1,997,342 in 2014. The series ends on August 31, 2015, so the last year is partial. Length bins start at their labels. The PC median body length was 172 characters, compared with 109 for gift cards and 205 for personal care.",
        )
        section(402, "Purchase verification and helpfulness")
        rows = []
        for i, cat in enumerate(CATS):
            z = v.loc[[cat]].set_index("verified_purchase")
            rows.append(
                [NAMES[i]]
                + [f"{z.loc[k, 'pos'] / z.loc[k, 'n']:.1%}" for k in ["Y", "N"]]
                + [f"{q.loc[cat, 'helpful'] / q.loc[cat, 'votes']:.1%}"]
            )
        table(
            428,
            ["Category", "Positive, verified", "Positive, other", "Helpful / votes"],
            rows,
            [122, 146, 126, 134],
            19,
        )
        para(
            554,
            "Positive ratings were about 10.9 percentage points more common among verified PC purchases. Differences in customer and product mix could contribute to this gap.",
            100,
            9.5,
        )
        section(607, "IV   /   Keep identical text in the same split")
        para(
            634,
            "We decode entities, remove HTML tags, lowercase and normalize whitespace while preserving negation. BLAKE2b of the combined text modulo 100 assigns buckets 0–69 to training, 70–84 to validation and 85–99 to testing. All buckets are used. Only training data determine the vocabulary, inverse document frequencies and model parameters.",
        )
        end(pdf)
        start(5, "PARTS V–VI     /     EVALUATION", "Which model performed best?")
        para(
            112,
            "Every 64th training row per block formed a reproducible 81,060-row subset for the vocabulary and 24-component SVD basis. The 35,000 unigram and bigram features use log term frequency and smoothed IDF from all 5,177,779 training reviews. No rating or category is an input.",
        )
        table(
            182,
            ["Partition", "Negative", "Neutral", "Positive", "Total"],
            [
                [k.title()] + [f"{int(z):,}" for z in [*row, row.sum()]]
                for k, row in s.iterrows()
            ],
            [118, 103, 103, 102, 102],
            21,
        )
        para(
            281,
            "Both Bayes models use smoothing 0.3. Balanced logistic regression uses C = 4. The online variant averages three passes of SGD with log loss. LightGBM fits 100 boosting iterations on SVD features. All classifiers use the full training partition.",
            101,
            9.6,
        )
        table(
            347,
            ["Model", "Valid macro F1", "Accuracy", "Macro F1", "Weighted F1"],
            [
                [{"MNB": "Multinomial NB", "Logistic": "Logistic regression"}.get(k, k)]
                + [f"{z:.4f}" for z in row]
                for k, row in score.iterrows()
            ],
            [139, 108, 90, 87, 104],
            20,
        )
        para(
            501,
            f"Validation macro F1 selected {name}. The other columns describe test performance. Its test macro F1 exceeds the majority baseline by {best.macro - score.loc['Majority', 'macro']:.4f}. Accuracy alone gives considerable credit for predicting the dominant positive class.",
            101,
            9.6,
        )
        section(569, "Confusion matrix for the selected model")
        table(
            596,
            ["Actual / predicted", "Negative", "Neutral", "Positive", "Class F1"],
            [
                [k.title()]
                + [f"{int(z):,}" for z in row]
                + [f"{classes.loc[k, 'f1-score']:.4f}"]
                for k, row in cm.iterrows()
            ],
            [144, 96, 96, 96, 96],
            20,
        )
        para(
            690,
            f"Neutral precision was {classes.loc['neutral', 'precision']:.1%} and recall was {classes.loc['neutral', 'recall']:.1%}. The model assigned {cm.loc['neutral', 'positive']:,} neutral reviews to positive and {cm.loc['neutral', 'negative']:,} to negative. Three-star wording often overlaps both extremes.",
            100,
            9,
        )
        end(pdf)
        start(
            6,
            "PARTS VI–IX     /     REPRODUCIBILITY",
            "Does the result hold across categories?",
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
            258,
            f"The unweighted average of the five category macro F1 scores is {groups.macro.mean():.4f}. The pooled score of {best.macro:.4f} reflects the influence of PC. Results measure new text within the observed categories. Products and customers can recur across partitions.",
        )
        para(
            333,
            f"On the 69,961 test reviews in the original four categories, macro F1 changed from 0.7317 to {matched.updated_macro:.4f}. Feature fitting also changed, so the difference cannot be attributed to PC alone. Future work could hold out entire products or later dates.",
            102,
            9.6,
        )
        section(409, "VII–IX   /   Testing and automation")
        para(
            436,
            "Unit and integration tests cover cleaning, hash assignment, batch processing, model probabilities, category totals and performance reconstructed from the confusion matrix. GitHub Actions runs tests and regenerates this report without credentials or raw reviews.",
        )
        section(524, "Appendix   /   Reproduce the study")
        para(
            551,
            "The Athena statements are in appendix/athena.sql. The scripts directory includes the pipeline runner. The package builds sparse matrices on disk and the notebooks inspect aggregate results offline. Reproduction needs the five original Kaggle TSVs for training.",
            102,
            9.7,
        )
        box(42, 635, 528, 60, PALE)
        text(54, 645, "uv run --locked pytest -q", 9, INK, True, family="monospace")
        text(54, 668, "bash scripts/run_pipeline.sh", 9, INK, True, family="monospace")
        text(
            42,
            713,
            "Dataset  /  kaggle.com/datasets/cynthiarempel/amazon-us-customer-reviews-dataset",
            8,
            TEAL,
        )
        end(pdf)


if __name__ == "__main__":
    render()
