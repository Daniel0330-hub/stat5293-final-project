"""Render a compact overview for the repository homepage."""

from pathlib import Path

import matplotlib.pyplot as plt

from amazon_review_sentiment.report import CATS, COLORS, INK, NAMES, TEAL, read

a = read("audit").loc[CATS]
s = read("scores").sort_values("validation_macro")
fig, (l, r) = plt.subplots(1, 2, figsize=(11.8, 3.75), layout="constrained")
l.set_title("Stars by category", loc="left", fontweight="bold", pad=14)
x = a[list("12345")].div(a.reviews, axis=0).mul(100)
x.index = NAMES
x.plot.barh(
    stacked=True,
    ax=l,
    color=[COLORS[0], "#e68d6b", COLORS[1], "#73baaf", TEAL],
    width=0.6,
)
l.legend(
    ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=8
)
l.set_xlim(0, 100)
l.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
l.invert_yaxis()
r.set_title("Test macro F1", loc="left", fontweight="bold", pad=14)
r.barh(
    s.index,
    s.macro,
    color=[TEAL if i == s.index[-1] else "#9ab0be" for i in s.index],
    height=0.6,
)
for i, v in enumerate(s.macro):
    r.text(v + 0.015, i, f"{v:.3f}", va="center", color=INK)
r.set_xlim(0, 0.91)
r.set_xlabel("Models ordered by validation macro F1")
for ax in [l, r]:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_ylabel("")
Path("reports/figures").mkdir(exist_ok=True)
fig.savefig("reports/figures/overview.png", dpi=145)
