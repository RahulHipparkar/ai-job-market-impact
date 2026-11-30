"""Draw two figures with plain labels for the Conclusions page of the website.

Each uses the same data as a figure on the Data Prep & EDA page, which keeps its own labels there:
- conclusions_postings.png: Indeed's job postings for the three sectors most exposed to AI and the other 44, as in
  indeed_sector_divergence.png, with the first interest rate rise and the ChatGPT release marked as on the
  Introduction page.
- conclusions_roles.png: the company job postings by kind of role, as in ats_role_family.png, with the
  customer-facing technical roles (solutions and forward deployed) grouped.

Input: data/processed/indeed_sector.csv and data/processed/ats_final.csv.
Output: figures/conclusions_postings.png, figures/conclusions_roles.png and their thumbnails.
usage: python src/make_conclusions_figures.py
"""

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.text import Text

from make_intro_figure import EVENTS, MUTED
from plotstyle import CONTROL, EXPOSED, PALETTE, apply_style, save

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"
GRIDLINE = "#DEDEDA"
GROUP = PALETTE[2]  # the customer-facing technical roles; the other bars keep the original colour
ROLE_LABELS = {"software_eng": "Software engineering", "sales_gtm": "Sales and go-to-market", "solutions": "Solutions",
               "forward_deployed": "Forward deployed", "product": "Product", "applied_ai": "Applied AI",
               "research": "Research", "data": "Data", "recruiting": "Recruiting", "other": "Other"}
CUSTOMER_FACING = ["solutions", "forward_deployed"]


def load_postings() -> tuple[pd.DataFrame, pd.Series]:
    """Monthly mean of the daily total-postings index for each sector group, as indeed_sector_divergence.png
    draws it, and the number of sectors in each group."""
    df = pd.read_csv(DATA / "indeed_sector.csv", parse_dates=["date"])
    d = df[df.variable == "total postings"]
    months = (d.groupby([pd.Grouper(key="date", freq="ME"), "sector_group"]).indeed_job_postings_index.mean()
              .unstack())
    return months, d.groupby("sector_group").display_name.nunique()


def load_roles() -> pd.Series:
    """Postings per role family, as ats_role_family.png counts them."""
    return pd.read_csv(DATA / "ats_final.csv", usecols=["role_family"]).role_family.value_counts()


def drawn_text(fig) -> list[Text]:
    """Every string the figure shows, after a draw so that tick labels exist. matplotlib also makes labels for
    ticks just outside the axis limits and does not draw them, so a tick label counts only inside the limits."""
    fig.canvas.draw()
    tick_labels, shown = set(), []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks():
                tick_labels.update({tick.label1, tick.label2})
                if lo <= tick.get_loc() <= hi and tick.label1.get_visible() and tick.label1.get_text().strip():
                    shown.append(tick.label1)
    return shown + [t for t in fig.findobj(Text)
                    if t not in tick_labels and t.get_visible() and t.get_text().strip()]


def check_layout(fig, name: str) -> None:
    """Stop if any two drawn strings overlap."""
    renderer = fig.canvas.get_renderer()
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in drawn_text(fig)]
    clashes = [(a, b) for (a, ba), (b, bb) in combinations(boxes, 2) if ba.overlaps(bb)]
    assert not clashes, f"{name}: overlapping text {clashes}"


def postings_figure():
    months, sizes = load_postings()
    exposed, others = int(sizes["ai_exposed"]), int(sizes["control"])
    assert exposed == 3, exposed  # the legend spells the number out
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(months.index, months["ai_exposed"], color=EXPOSED, lw=2, label="Three areas most exposed to AI")
    ax.plot(months.index, months["control"], color=CONTROL, lw=2, label=f"Other {others} areas of work")
    ax.axhline(100, color=GRIDLINE, lw=1)
    ax.autoscale_view()
    bottom, _ = ax.get_ylim()
    ticks = [t for t in ax.get_yticks() if bottom <= t <= months.max().max()]  # the original's tick marks
    top = months.max().max() * 1.12  # headroom for the event labels, as on the Introduction page
    for day, label, align in EVENTS:
        x = pd.Timestamp(day)
        ax.axvline(x, color=MUTED, ls="--", lw=1)
        nudge = pd.Timedelta(days=-30 if align == "right" else 30)
        ax.text(x + nudge, top * 0.98, label, ha=align, va="top", fontsize=9, color=MUTED)
    ax.set_ylim(bottom, top)
    ax.set_yticks(ticks)
    ax.set_title(f"Job postings on Indeed, {months.index.min():%Y} to {months.index.max():%Y}")
    ax.set_xlabel("")
    ax.set_ylabel("Job postings (February 2020 = 100)")
    ax.legend(frameon=False, loc="center right")
    return fig


def roles_figure():
    counts = load_roles()
    named = counts.drop("other").sort_values(ascending=False, kind="stable")
    order = [*named.index, "other"]  # largest named role at the top, the catch-all at the bottom
    y = list(range(len(order)))[::-1]
    values = [int(counts[r]) for r in order]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(y, values, color=[GROUP if r in CUSTOMER_FACING else EXPOSED for r in order])
    for yy, v in zip(y, values):
        ax.text(v + 8, yy, f"{v:,}", va="center", fontsize=9, color=MUTED)
    rows = [y[order.index(r)] for r in CUSTOMER_FACING]
    total = sum(int(counts[r]) for r in CUSTOMER_FACING)
    x = max(int(counts[r]) for r in CUSTOMER_FACING) + 140  # clear of the two value labels
    lo, hi = min(rows) - 0.3, max(rows) + 0.3
    ax.plot([x - 25, x, x, x - 25], [lo, lo, hi, hi], color=GROUP, lw=1.5)
    ax.text(x + 30, (lo + hi) / 2, f"Customer-facing technical roles: {total:,}", va="center", color=GROUP,
            fontweight="bold")
    ax.set_yticks(y, [ROLE_LABELS[r] for r in order])
    ax.set_title(f"{int(counts.sum()):,} job postings at AI and software companies, by kind of role")
    ax.set_xlabel("Number of postings")
    ax.set_ylabel("")
    ax.grid(axis="y", visible=False)
    return fig


def main() -> None:
    apply_style()
    for name, make in [("conclusions_postings", postings_figure), ("conclusions_roles", roles_figure)]:
        fig = make()
        check_layout(fig, name)
        save(fig, name)
        plt.close(fig)
        print(f"saved figures/{name}.png and its thumbnail")


if __name__ == "__main__":
    main()
