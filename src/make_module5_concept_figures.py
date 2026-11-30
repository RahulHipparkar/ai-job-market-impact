"""Draw the explanatory figures for the Gradient Boosting page from made-up data.

Output: figures/gb_concept_1.png (the model as a running sum of small trees, each fitted to the residuals the
trees before it left) and figures/gb_concept_2.png (what the learning rate does, and why too many trees
overfit), and for the XGBoost page figures/xgb_concept_1.png (the penalties on leaf weights, lambda, and on splits,
gamma, on the same example) and figures/xgb_concept_2.png (early stopping as a procedure, beside the page's own
three-way split). Every number is invented and printed so the arithmetic can be checked, except the split sizes in
xgb_concept_2's right panel, which are the XGBoost page's real fit, validation and test counts. The XGBoost leaf
outputs, split gains and pruning thresholds are checked against xgboost itself.

The example is a one-dimensional regression with squared-error loss, so the residual each tree is fitted to is
exactly the negative gradient of the loss. It is kept apart from the page's real model, a three-class
classifier: nothing here is drawn from the job postings.

These are inline Overview images, not figure cards, so unlike make_module4_concept_figures.py this script
writes no thumbnails. Each figure is saved uncropped at a fixed pixel size, so the size is exact: the four-panel
gb_concept_1 at the squarer 1611 x 1290 and the two-panel gb_concept_2 at the wider 1645 x 1093, the sizes
ab_concept_2 and ab_concept_1 had when these were drawn (the AdaBoost figures were later made shorter, so that
their unchanged text also shows at 10 px or more). The site shows Overview images at most 460 px
high (site/styles.scss), and the text is sized from that cap so the smallest of it is 10 px on screen.

Layout: the shared pieces come first (sizes, saving, exact numbers, the made-up data, the check on the drawn
text), then one section per page, ending in the function that draws that page's figures. PAGES lists those
functions in order, so the XGBoost pair is one more section and one more entry in PAGES.

usage: python src/make_module5_concept_figures.py
"""

import math
import re
from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb
from matplotlib.text import Text
from PIL import Image
from sklearn.ensemble import GradientBoostingRegressor

from plotstyle import FIGDIR, PALETTE, apply_style

MUTED, FAINT, TEXT = "#6B6B66", "#8A8A84", "#1C1C1A"
GHOST = "#CFCFCA"  # an earlier round, drawn behind the current one

# ---------------------------------------------------------------- shared: size, saving, legibility

DPI = 150  # as plotstyle.save
SITE_MAX_HEIGHT = 460  # px: site/styles.scss caps `main img` at this height, its 1 px border included
SITE_BORDER = 1
PHONE_WIDTH = 390  # px, a common phone viewport, for the legibility report
MIN_TEXT_PX = 10.0  # the smallest text, in CSS px, when the image is shown at the site's cap


def page_gutter(viewport: float) -> float:
    """site/styles.scss: $page-gutter = clamp(24px, 5vw, 72px), on both sides of the content column."""
    return min(max(24.0, 0.05 * viewport), 72.0)


def shown_scale(size_px: tuple[int, int], viewport: float | None = None) -> float:
    """CSS px per image px as the site shows the image: no taller than the height cap and, on a narrow
    viewport, no wider than the content column (img-fluid: max-width 100%)."""
    w, h = size_px
    scale = min(1.0, (SITE_MAX_HEIGHT - 2 * SITE_BORDER) / h)
    if viewport is not None:
        scale = min(scale, (viewport - 2 * page_gutter(viewport) - 2 * SITE_BORDER) / w)
    return scale


def text_points(size_px: tuple[int, int], css_px: float = MIN_TEXT_PX) -> float:
    """The font size in points that shows as css_px at the height cap, rounded up to a tenth of a point."""
    return math.ceil(10 * css_px / (DPI / 72 * shown_scale(size_px))) / 10


def new_figure(size_px: tuple[int, int], **subplots):
    return plt.subplots(figsize=(size_px[0] / DPI, size_px[1] / DPI), **subplots)


def save_inline(fig, name: str, size_px: tuple[int, int]) -> None:
    """Save at exactly size_px, with no thumbnail: no bbox_inches="tight", so the canvas is not cropped."""
    path = FIGDIR / f"{name}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    with Image.open(path) as im:
        assert im.size == size_px, (name, im.size, size_px)
    print(f"saved {path.relative_to(FIGDIR.parent)}: {size_px[0]} x {size_px[1]} px; no thumbnail written")


def drawn_text(fig) -> list[tuple[str, Text]]:
    """Every piece of text the saved image shows, with where it sits: titles, labels, annotations, legend
    entries and the tick labels inside each axis's limits."""
    fig.canvas.draw()
    names = {ax: f"panel {i + 1}" for i, ax in enumerate(fig.axes)}
    labels = {id(lab): names[ax] for ax in fig.axes for lab in (ax.xaxis.label, ax.yaxis.label)}
    tick_labels, shown = set(), []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.majorTicks + axis.minorTicks:
                tick_labels.update({id(tick.label1), id(tick.label2)})
            if not ax.axison:  # ax.axis("off"): no tick labels are drawn
                continue
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                label = tick.label1
                if tick.get_visible() and label.get_visible() and label.get_text() and \
                        lo - 1e-9 <= tick.get_loc() <= hi + 1e-9:
                    shown.append((names[ax] + " tick", label))
    for t in fig.findobj(Text):
        if id(t) not in tick_labels and t.get_visible() and t.get_text().strip():
            shown.append((names.get(t.axes) or labels.get(id(t), "figure"), t))
    return shown


def report_text(fig, size_px: tuple[int, int]) -> None:
    """Print every drawn text that holds a number, then the smallest text size as the site shows it."""
    shown = drawn_text(fig)
    print("every number drawn in the figure:")
    for where, t in shown:
        if any(c.isdigit() for c in t.get_text()):
            print(f"  [{where}] {t.get_text()!r}")
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    boxes = [(where, t, t.get_window_extent(renderer)) for where, t in shown]
    outside = [t.get_text() for _, t, b in boxes
               if b.x0 < canvas.x0 - 0.5 or b.x1 > canvas.x1 + 0.5 or b.y0 < canvas.y0 - 0.5 or b.y1 > canvas.y1 + 0.5]
    overlapping = [(a.get_text(), c.get_text()) for i, (_, a, ba) in enumerate(boxes) for _, c, bc in boxes[i + 1:]
                   if ba.overlaps(bc) and not (ba.width == 0 or bc.width == 0)]
    print(f"layout check: text running off the canvas {outside or 'none'}; text overlapping other text "
          f"{overlapping or 'none'}")
    assert not outside and not overlapping
    smallest = min(t.get_fontsize() for _, t in shown)
    desktop = smallest * DPI / 72 * shown_scale(size_px)
    phone = smallest * DPI / 72 * shown_scale(size_px, PHONE_WIDTH)
    w, h = size_px
    s = shown_scale(size_px)
    print(f"legibility: smallest text {smallest:.1f} pt = {smallest * DPI / 72:.1f} image px. The site shows the "
          f"image {w * s:.0f} x {h * s:.0f} px (capped at {SITE_MAX_HEIGHT} px high), where it is {desktop:.1f} px; "
          f"on a {PHONE_WIDTH} px phone the image is {w * shown_scale(size_px, PHONE_WIDTH):.0f} px wide and it "
          f"is {phone:.1f} px")


def font_sizes(size_px: tuple[int, int]) -> tuple[dict, float]:
    """rcParams for a figure of this size, and the base size, so its smallest text is MIN_TEXT_PX on the site."""
    base = text_points(size_px)
    return {"font.size": base, "axes.labelsize": base, "xtick.labelsize": base, "ytick.labelsize": base,
            "legend.fontsize": base, "axes.titlesize": round(base * 1.1, 1),
            "figure.titlesize": round(base * 1.2, 1)}, base


# ---------------------------------------------------------------- shared: exact numbers

def exact(q: Fraction, plus: bool = False) -> str:
    """q written exactly: as a decimal when it terminates, as a fraction when it does not. Minus is U+2212."""
    sign = "−" if q < 0 else ("+" if plus and q > 0 else "")
    q = abs(q)
    d, twos, fives = q.denominator, 0, 0
    while d % 2 == 0:
        d, twos = d // 2, twos + 1
    while d % 5 == 0:
        d, fives = d // 5, fives + 1
    if d != 1:
        return f"{sign}{q.numerator}/{q.denominator}"
    places = max(twos, fives)
    digits = str(q.numerator * 10 ** places // q.denominator).rjust(places + 1, "0")
    return sign + (f"{digits[:-places]}.{digits[-places:]}" if places else digits)


def parse(s: str) -> Fraction:
    """Read back a number as exact() wrote it."""
    return Fraction(s.replace("−", "-").lstrip("+"))


def floats(values) -> np.ndarray:
    return np.array([float(v) for v in values])


def markdown(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|",
            *("| " + " | ".join(r) + " |" for r in rows)]


# ---------------------------------------------------------------- shared: the made-up data

# 20 points on x = 1..20 around a smooth curve, y rounded to one decimal. SEED is one of the seeds for which
# every number in the worked example is a terminating decimal of at most four places and the three hand-worked
# trees split in three different places; gradient_boosting_figures checks both.
SEED = 205
N_POINTS = 20
NOISE_SD = 0.9
N_HELD_OUT = 500  # new made-up points from the same curve, for the held-out error


def true_curve(x):
    return 6 + 3 * np.sin(x / 3.2)


def made_up_data() -> dict:
    rng = np.random.default_rng(SEED)
    x = np.arange(1, N_POINTS + 1)
    y = np.round(true_curve(x) + rng.normal(0, NOISE_SD, N_POINTS), 1)
    x_new = rng.uniform(0.5, N_POINTS + 0.5, N_HELD_OUT)
    y_new = true_curve(x_new) + rng.normal(0, NOISE_SD, N_HELD_OUT)
    return {"x": x, "y": y, "y_exact": [Fraction(str(v)) for v in y], "x_new": x_new, "y_new": y_new}


def step_xy(x: np.ndarray, values) -> tuple[np.ndarray, np.ndarray]:
    """Vertices of the step function equal to values[i] on (x[i] − 0.5, x[i] + 0.5). The points sit on
    whole numbers and every split falls halfway between two of them, so this is the model everywhere."""
    edges = np.r_[x - 0.5, x[-1] + 0.5]
    return np.repeat(edges, 2)[1:-1], np.repeat(np.asarray(values, float), 2)


# ---------------------------------------------------------------- Gradient Boosting

GB1_PX = (1611, 1290)  # ab_concept_2.png's size when this was drawn: the squarer canvas, for the four panels
GB2_PX = (1645, 1093)  # ab_concept_1.png's size when this was drawn: the wider canvas, for the two panels
BY_HAND_RATE = Fraction(1, 2)  # learning rate of the three trees worked by hand
BY_HAND_ROUNDS = 3
TABLE_X = (3, 7, 9, 14, 18)  # the points in the worked table
LEFT_RATES = (0.01, 0.1, 0.5)  # gb_concept_2, left panel
RIGHT_RATES = (0.1, 0.5)  # gb_concept_2, right panel
MAX_TREES = 1000
RATE_COLOR = {0.01: PALETTE[1], 0.1: PALETTE[2], 0.5: PALETTE[3]}
RATE_WORDS = {0.01: "too small, not there yet", 0.1: "about right", 0.5: "too large, follows the noise"}
POINT, MODEL, TREE, RESIDUAL = PALETTE[0], TEXT, PALETTE[2], PALETTE[3]


def fit_stump(x: np.ndarray, r: list[Fraction]) -> dict:
    """The one-split regression tree a squared-error tree learner picks, in exact arithmetic: the split, halfway
    between two neighbouring x values, that most lowers the squared error, and the mean residual on each side.

    Splitting n residuals with sum S into k on the left (sum L) and n − k on the right lowers the squared error
    by L²/k + (S − L)²/(n − k) − S²/n, so the best split is the one with the largest L²/k + (S − L)²/(n − k).
    """
    assert np.all(np.diff(x) > 0)
    n, total = len(r), sum(r)
    gains, left = [], Fraction(0)
    for k in range(1, n):
        left += r[k - 1]
        gains.append((left * left / k + (total - left) ** 2 / (n - k), k, left))
    best = max(gains)
    assert sum(g[0] == best[0] for g in gains) == 1, "two splits tie"
    _, k, left = best
    return {"threshold": Fraction(int(x[k - 1]) + int(x[k]), 2), "n": (k, n - k), "sum": (left, total - left),
            "value": (left / k, (total - left) / (n - k))}


def stump_output(stump: dict, x) -> Fraction:
    return stump["value"][0] if x < stump["threshold"] else stump["value"][1]


def side(stump: dict, x) -> str:
    return f"x {'<' if x < stump['threshold'] else '>'} {exact(stump['threshold'])}"


def boost_by_hand(d: dict) -> tuple[Fraction, list[dict]]:
    """Gradient boosting with squared-error loss, in exact arithmetic: F0 = mean of y; then each round fits a
    stump h to the residuals y − F and adds the learning rate times it, F ← F + rate × h."""
    y = d["y_exact"]
    f0 = sum(y) / len(y)
    current, rounds = [f0] * len(y), []
    for m in range(BY_HAND_ROUNDS):
        residual = [a - b for a, b in zip(y, current)]
        stump = fit_stump(d["x"], residual)
        h = [stump_output(stump, x) for x in d["x"]]
        updated = [a + BY_HAND_RATE * b for a, b in zip(current, h)]
        rounds.append({"round": m + 1, "current": current, "residual": residual, "stump": stump, "h": h,
                       "updated": updated})
        current = updated
    return f0, rounds


def booster(rate: float, n_trees: int) -> GradientBoostingRegressor:
    return GradientBoostingRegressor(loss="squared_error", learning_rate=rate, max_depth=1, n_estimators=n_trees,
                                     random_state=SEED)


def check_against_sklearn(d: dict, f0: Fraction, rounds: list[dict]) -> None:
    X = d["x"].reshape(-1, 1)
    gb = booster(float(BY_HAND_RATE), BY_HAND_ROUNDS).fit(X, d["y"])
    same_start = math.isclose(float(gb.init_.constant_.ravel()[0]), float(f0), abs_tol=1e-12)
    same_splits = all(math.isclose(t.tree_.threshold[0], float(r["stump"]["threshold"]))
                      for t, r in zip(gb.estimators_[:, 0], rounds))
    same_fit = all(np.allclose(p, [float(v) for v in r["updated"]], rtol=0, atol=1e-9)
                   for p, r in zip(gb.staged_predict(X), rounds))
    assert same_start and same_splits and same_fit
    print(f"sklearn GradientBoostingRegressor(loss='squared_error', learning_rate={float(BY_HAND_RATE)}, "
          f"max_depth=1, n_estimators={BY_HAND_ROUNDS}) on the same 20 points: same starting constant "
          f"{same_start}, same splits {same_splits}, same predictions after each tree to 1e-9 {same_fit}")


def mean_square(values) -> Fraction:
    values = list(values)
    return sum(v * v for v in values) / len(values)


def print_by_hand(d: dict, f0: Fraction, rounds: list[dict]) -> None:
    """The worked example, every number exact, and each table re-read from its printed text and re-checked."""
    y, xs = d["y_exact"], list(d["x"])
    print(f"made-up data: {N_POINTS} points, x = 1..{N_POINTS}, y = 6 + 3 sin(x / 3.2) + noise (sd {NOISE_SD}), "
          f"rounded to one decimal; seed {SEED}")
    print("  y =", ", ".join(exact(v) for v in y))
    print(f"starting constant F0 = mean of y = {exact(sum(y))} / {N_POINTS} = {exact(f0)}")
    print(f"learning rate {exact(BY_HAND_RATE)}, trees of depth 1 (one split), {BY_HAND_ROUNDS} trees")

    print("\nworked table, first two rounds (paste as markdown):")
    rate = exact(BY_HAND_RATE)
    header = ["Point x", "Round", "Target y", "Current prediction", "Residual y − prediction", "Tree's side",
              "Tree output h(x)", f"{rate} × h(x)", "Updated prediction"]
    rows = []
    for r in rounds[:2]:
        for x in TABLE_X:
            i = xs.index(x)
            rows.append([str(x), str(r["round"]), exact(y[i]), exact(r["current"][i]), exact(r["residual"][i]),
                         side(r["stump"], x), exact(r["h"][i]), exact(BY_HAND_RATE * r["h"][i]),
                         exact(r["updated"][i])])
    print("\n".join(markdown(header, rows)))
    ok = True
    for row in rows:
        target, current, residual, h, step, updated = (parse(row[k]) for k in (2, 3, 4, 6, 7, 8))
        ok &= target - current == residual and parse(rate) * h == step and current + step == updated
    for a, b in zip(rows[:len(TABLE_X)], rows[len(TABLE_X):]):
        ok &= a[8] == b[3]  # round 2 starts from round 1's updated prediction
    print(f"check, from the printed text alone: residual = target − current, {rate} × output = the next column, "
          f"current + that = updated, and round 2 starts where round 1 ended, in every row: {ok}")
    assert ok

    print("\nwhere each tree output comes from (the mean residual on each side of the split):")
    leaf_rows = []
    for r in rounds:
        s = r["stump"]
        for k, rel in enumerate(("<", ">")):
            leaf_rows.append([str(r["round"]), f"x {rel} {exact(s['threshold'])}", str(s["n"][k]),
                              exact(s["sum"][k]), exact(s["value"][k])])
    print("\n".join(markdown(["Tree", "Side", "Points", "Sum of their residuals", "Tree output = sum ÷ points"],
                             leaf_rows)))
    ok = all(parse(row[3]) / int(row[2]) == parse(row[4]) for row in leaf_rows)
    print(f"check, from the printed text alone: sum ÷ points = output in every row: {ok}")
    assert ok

    print("\nall 20 points, every round (F1, F2, F3: the prediction after 1, 2, 3 trees):")
    header = ["x", "y", "y − F0", "F1", "y − F1", "F2", "y − F2", "F3", "y − F3"]
    rows = []
    for i, x in enumerate(xs):
        row = [str(x), exact(y[i]), exact(rounds[0]["residual"][i])]
        for r in rounds:
            row += [exact(r["updated"][i]), exact(y[i] - r["updated"][i])]
        rows.append(row)
    print("\n".join(markdown(header, rows)))
    squares = [mean_square(rounds[0]["residual"])] + [mean_square(a - b for a, b in zip(y, r["updated"]))
                                                       for r in rounds]
    print("mean squared residual (training error) before any tree and after each: "
          + ", ".join(exact(q) if exact(q) == f"{float(q):.4f}".rstrip("0") else f"{exact(q)} ≈ {float(q):.4f}"
                    for q in squares))

    terminating = all("/" not in exact(v) and len(exact(v).partition(".")[2]) <= 4
                      for r in rounds[:2] for v in [*r["residual"], *r["h"], *r["updated"]])
    distinct = len({r["stump"]["threshold"] for r in rounds}) == len(rounds)
    print(f"seed check: first two rounds all terminating decimals of at most four places {terminating}; "
          f"three different splits {distinct}")
    assert terminating and distinct


def running_sum_figure(d: dict, f0: Fraction, rounds: list[dict]) -> None:
    """Figure 1: four panels, the residuals shrinking round by round and the running sum that results.

    The numbers written in the panels are mean squared residuals, Σ(y − F)² / 20, with no ½: the ½ belongs to the
    loss in the subtitle, where it makes the negative gradient equal the residual.
    """
    x, y = d["x"], d["y"]
    after = [floats(r["updated"]) for r in rounds]
    left = [floats(r["residual"]) for r in rounds]  # left[m] = y − F_m, the target of tree m + 1
    squares = [float(mean_square(r["residual"])) for r in rounds] + [float(np.mean((y - after[-1]) ** 2))]
    reach = 1.12 * np.abs(y - float(f0)).max()  # the same vertical span in every panel, so bars compare
    head, foot = 3.4, 1.0  # room above and below the data for the notes, the same in every panel
    rate = exact(BY_HAND_RATE)
    rc, base = font_sizes(GB1_PX)
    with plt.rc_context(rc):
        fig, axes = new_figure(GB1_PX, nrows=2, ncols=2)
        a1, a2, a3, a4 = axes.flat

        def residual_bars(ax, top, bottom, color=RESIDUAL, lw=2.4, z=3):
            ax.vlines(x, bottom, top, color=color, lw=lw, zorder=z)

        def tree_text(ax, m):
            s = rounds[m]["stump"]
            ax.text(0.98, 0.98, f"tree {m + 1}, fitted to y − F{m}:\nsplit at x = {exact(s['threshold'])}\n"
                                f"h{m + 1} = {exact(s['value'][0], True)} left, {exact(s['value'][1], True)} right",
                    transform=ax.transAxes, ha="right", va="top", color=TREE, linespacing=1.3)

        def squares_text(ax, lines, x0=0.02):
            """The mean squared residuals, each under that name, in the panel's lower left."""
            ax.text(x0, 0.03, "\n".join(["mean squared residual", *lines]), transform=ax.transAxes,
                    va="bottom", color=RESIDUAL, linespacing=1.3)

        # round 1: the data, the start, the model after one tree and what it still gets wrong
        a1.axhline(float(f0), color=FAINT, lw=1.6, ls="--", zorder=2)
        a1.text(20.4, float(f0) + 0.25, f"start: F0 = {exact(f0)}", ha="right", va="bottom", color=MUTED)
        residual_bars(a1, y, after[0])
        a1.plot(*step_xy(x, after[0]), color=MODEL, lw=2.4, zorder=4)
        a1.scatter(x, y, s=40, color=POINT, zorder=5)
        tree_text(a1, 0)
        squares_text(a1, [f"before tree 1: {squares[0]:.2f}", f"after tree 1: {squares[1]:.2f}"])
        a1.set_title(f"Round 1: the mean, plus {rate} × tree 1", loc="left")
        a1.set_ylabel("y (made up)")
        a1.set_ylim(float(f0) - reach - foot, float(f0) + reach + head)

        # rounds 2 and 3: the residuals as the new target, the tree fitted to them, and the part that is added
        for ax, m in ((a2, 1), (a3, 2)):
            ax.axhline(0, color=FAINT, lw=1.2, zorder=2)
            if m == 2:
                residual_bars(ax, left[1], 0, color=GHOST, lw=6, z=1)
            residual_bars(ax, left[m], 0)
            ax.scatter(x, left[m], s=40, color=RESIDUAL, zorder=5)
            ax.plot(*step_xy(x, floats(rounds[m]["h"])), color=TREE, lw=2.4, zorder=4)
            ax.plot(*step_xy(x, floats(BY_HAND_RATE * h for h in rounds[m]["h"])), color=TREE, lw=1.6,
                    ls=(0, (3, 2)), zorder=4)
            tree_text(ax, m)
            ax.set_ylim(-reach - foot, reach + head)
            ax.set_ylabel(f"residual y − F{m}(x)\n= negative gradient")
        squares_text(a2, [f"after tree 1: {squares[1]:.2f}"])
        squares_text(a3, [f"after tree 2: {squares[2]:.2f}", f"before tree 2 (grey): {squares[1]:.2f}"],
                     x0=0.075)  # clear of the point at x = 1
        a2.set_title("Round 2: tree 2 fits those residuals", loc="left")
        a3.set_title("Round 3: again, on smaller residuals", loc="left")

        # the running sum after three trees
        a4.axhline(float(f0), color=FAINT, lw=1.6, ls="--", zorder=2)
        residual_bars(a4, y, after[-1])
        a4.plot(*step_xy(x, after[-1]), color=MODEL, lw=2.4, zorder=4)
        a4.scatter(x, y, s=40, color=POINT, zorder=5)
        a4.text(0.98, 0.98, f"F3(x) = {exact(f0)} + {rate}·h1(x)\n+ {rate}·h2(x) + {rate}·h3(x)",
                transform=a4.transAxes, ha="right", va="top", color=MODEL, linespacing=1.3)
        squares_text(a4, [f"after tree 3: {squares[3]:.2f}"])
        a4.set_title("Final: the running sum of three trees", loc="left")
        a4.set_ylabel("y (made up)")
        a4.set_ylim(float(f0) - reach - foot, float(f0) + reach + head)

        for ax in axes.flat:
            ax.set_xlim(0.5, N_POINTS + 0.5)
            ax.set_xticks([1, 5, 10, 15, 20])
        for ax in (a1, a4):
            ax.set_yticks([2, 4, 6, 8, 10])
        for ax in (a2, a3):
            ax.set_yticks([-4, -2, 0, 2, 4])
        for ax in axes[1]:
            ax.set_xlabel("x (made up)")

        handles = [plt.Line2D([], [], marker="o", ls="", color=POINT, ms=7, label="made-up point"),
                   plt.Line2D([], [], color=RESIDUAL, lw=2.4, label="residual: what F(x) still misses"),
                   plt.Line2D([], [], color=MODEL, lw=2.4, label="model so far, F(x)"),
                   plt.Line2D([], [], color=TREE, lw=2.4, label="tree fitted this round, h(x)"),
                   plt.Line2D([], [], color=FAINT, lw=1.6, ls="--", label="starting constant F0 = mean of y"),
                   plt.Line2D([], [], color=TREE, lw=1.6, ls=(0, (3, 2)), label=f"{rate} × h(x): the part added")]
        fig.legend(handles=handles, loc="lower center", ncols=2, frameon=False, bbox_to_anchor=(0.5, 0.0),
                   columnspacing=2.0, handlelength=2.2)
        fig.suptitle(f"Gradient boosting by hand: {N_POINTS} made-up points, one-split trees, learning rate {rate}",
                     x=0.01, y=0.985, ha="left").set_in_layout(False)
        fig.text(0.01, 0.948, "With squared-error loss L = ½(y − F)², the negative gradient −∂L/∂F is y − F, the "
                 "residual, so\neach tree is fitted to the residuals left so far. Mean squared residual = "
                 f"Σ(y − F)² / {N_POINTS}.", ha="left", va="top", color=MUTED, fontsize=base, linespacing=1.3)
        fig.tight_layout(rect=(0, 0.1, 1, 0.885), h_pad=1.0, w_pad=1.5)
        print(f"\ngb_concept_1: all four panels: learning rate {rate}, depth 1, trees 1 to {BY_HAND_ROUNDS} "
              f"(panel 1: tree 1; panel 2: tree 2; panel 3: tree 3; panel 4: all three)")
        report_text(fig, GB1_PX)
        save_inline(fig, "gb_concept_1", GB1_PX)


def staged_errors(d: dict) -> tuple[dict, dict, dict]:
    """For each learning rate, the fitted model and its training and held-out mean squared error after
    1..MAX_TREES trees."""
    X, X_new = d["x"].reshape(-1, 1), d["x_new"].reshape(-1, 1)
    models, train, held = {}, {}, {}
    for rate in sorted(set(LEFT_RATES) | set(RIGHT_RATES)):
        gb = booster(rate, MAX_TREES).fit(X, d["y"])
        assert all(t.tree_.node_count == 3 and t.tree_.threshold[0] % 1 == 0.5 for t in gb.estimators_[:, 0])
        models[rate] = gb
        train[rate] = np.array([np.mean((d["y"] - p) ** 2) for p in gb.staged_predict(X)])
        held[rate] = np.array([np.mean((d["y_new"] - p) ** 2) for p in gb.staged_predict(X_new)])
    return models, train, held


def learning_rate_figure(d: dict, f0: Fraction) -> None:
    """Figure 2: three learning rates at one tree count, and the training and held-out error as trees are added."""
    x, y = d["x"], d["y"]
    models, train, held = staged_errors(d)
    best = {rate: int(held[rate].argmin()) + 1 for rate in held}
    n_left = best[0.1]  # the left panel stops where learning rate 0.1 does best on new points
    rc, _ = font_sizes(GB2_PX)
    with plt.rc_context(rc):
        fig, (a1, a2) = new_figure(GB2_PX, ncols=2)

        grid = np.linspace(0.5, N_POINTS + 0.5, 400)
        a1.plot(grid, true_curve(grid), color=FAINT, lw=1.6, ls="--", zorder=2)
        for rate in LEFT_RATES:
            fit = list(models[rate].staged_predict(x.reshape(-1, 1)))[n_left - 1]
            a1.plot(*step_xy(x, fit), color=RATE_COLOR[rate], lw=2.6, zorder=3,
                    label=f"{rate}: {RATE_WORDS[rate]}")
        a1.scatter(x, y, s=46, color=POINT, zorder=5)
        a1.set_xlim(0.5, N_POINTS + 0.5)
        a1.set_xticks([1, 5, 10, 15, 20])
        a1.set_ylim(1, 12.2)
        a1.set_xlabel("x (made up)")
        a1.set_ylabel("y (made up)")
        a1.set_title(f"Three learning rates,\n{n_left} trees each", loc="left")
        a1.legend(loc="upper right", frameon=False, title="learning rate", alignment="left",
                  handlelength=1.6, borderaxespad=0.2)

        trees = np.arange(1, MAX_TREES + 1)
        a2.axvline(n_left, color=FAINT, lw=1.2, ls=":", zorder=1)
        a2.text(n_left * 1.1, 3.7, f"{n_left} trees:\nthe left panel", color=MUTED, va="top")
        for rate in RIGHT_RATES:
            c = RATE_COLOR[rate]
            a2.plot(trees, train[rate], color=c, lw=2.0, ls=(0, (4, 2)), zorder=3)
            a2.plot(trees, held[rate], color=c, lw=2.6, zorder=4)
            k = best[rate]
            a2.scatter([k], [held[rate][k - 1]], s=90, color=c, edgecolor="white", lw=1.5, zorder=6)
        a2.annotate(f"0.5: lowest\nat {best[0.5]} trees", xy=(best[0.5], held[0.5][best[0.5] - 1]),
                    xytext=(8.5, 0.08), ha="right", va="bottom", color=RATE_COLOR[0.5],
                    arrowprops={"arrowstyle": "->", "color": RATE_COLOR[0.5], "lw": 1.2})
        a2.annotate(f"0.1: lowest\nat {best[0.1]} trees", xy=(best[0.1], held[0.1][best[0.1] - 1]),
                    xytext=(130, 0.72), ha="left", va="bottom", color=RATE_COLOR[0.1],
                    arrowprops={"arrowstyle": "->", "color": RATE_COLOR[0.1], "lw": 1.2})
        a2.set_xscale("log")
        a2.set_xlim(1, MAX_TREES)
        a2.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
        a2.xaxis.set_minor_formatter(plt.NullFormatter())
        a2.set_ylim(0, 6)
        a2.set_xlabel("Number of trees (log scale)")
        a2.set_ylabel("Mean squared error")
        a2.set_title("Training error keeps falling;\nheld-out error turns back up", loc="left")
        key = [plt.Line2D([], [], color=TEXT, lw=2.6, label=f"held-out error ({N_HELD_OUT} new points)"),
               plt.Line2D([], [], color=TEXT, lw=2.0, ls=(0, (4, 2)), label="training error (the 20 points)"),
               *(plt.Line2D([], [], color=RATE_COLOR[r], lw=2.6, label=f"learning rate {r}") for r in RIGHT_RATES)]
        a2.legend(handles=key, loc="upper right", frameon=False, handlelength=2.2, borderaxespad=0.2)

        handles = [plt.Line2D([], [], marker="o", ls="", color=POINT, ms=8, label="made-up point"),
                   plt.Line2D([], [], color=FAINT, lw=1.6, ls="--", label="curve the points were drawn around")]
        fig.legend(handles=handles, loc="lower left", ncols=2, frameon=False, bbox_to_anchor=(0.0, 0.0))
        fig.suptitle(f"Learning rate and number of trees, on the same {N_POINTS} made-up points (one-split trees)",
                     x=0.01, ha="left").set_in_layout(False)
        fig.tight_layout(rect=(0, 0.05, 1, 0.955), w_pad=2.5)

        print(f"\ngb_concept_2: depth 1 throughout. Left panel: learning rates {', '.join(map(str, LEFT_RATES))}, "
              f"{n_left} trees each. Right panel: learning rates {', '.join(map(str, RIGHT_RATES))}, 1 to "
              f"{MAX_TREES:,} trees; held-out error on {N_HELD_OUT} new made-up points from the same curve and "
              f"noise")
        for rate in sorted(held):
            k = best[rate]
            print(f"  learning rate {rate}: held-out error lowest at {k} trees ({held[rate][k - 1]:.4f}); "
                  f"training error there {train[rate][k - 1]:.4f}; after {n_left} trees training "
                  f"{train[rate][n_left - 1]:.4f}, held-out {held[rate][n_left - 1]:.4f}; after {MAX_TREES:,} "
                  f"trees training {train[rate][-1]:.4f}, held-out {held[rate][-1]:.4f}")
        print(f"  starting constant F0 = {exact(f0)} for every rate; before any tree, training error "
              f"{float(np.mean((y - float(f0)) ** 2)):.4f}, held-out {float(np.mean((d['y_new'] - float(f0)) ** 2)):.4f}")
        named = sorted(set(best.values()))  # every tree count a caption can name: where each rate is lowest
        print(f"held-out error for every learning rate at {', '.join(map(str, named))} trees "
              "(bold = that rate's lowest; paste as markdown):")
        rows = [[str(rate), *(f"**{held[rate][k - 1]:.4f}**" if k == best[rate] else f"{held[rate][k - 1]:.4f}"
                              for k in named)]
                for rate in sorted(held)]
        print("\n".join(markdown(["Learning rate", *(f"{k} trees" for k in named)], rows)))
        report_text(fig, GB2_PX)
        save_inline(fig, "gb_concept_2", GB2_PX)


def gradient_boosting_figures(d: dict) -> None:
    f0, rounds = boost_by_hand(d)
    print_by_hand(d, f0, rounds)
    check_against_sklearn(d, f0, rounds)
    running_sum_figure(d, f0, rounds)
    learning_rate_figure(d, f0)


# ---------------------------------------------------------------- XGBoost

# The gradient boosting example extended: the same 20 points, the same three one-split trees (learning rate 0.5),
# now with XGBoost's two penalties and its early stopping. Each figure has two panels, so both take the wider canvas.
XGB1_PX = GB2_PX
XGB2_PX = GB2_PX
LAMBDAS_SHOWN = (0, 1, 10)  # marked in the figure and tabulated; 1 is XGBoost's default
LAMBDA_MAX = 20
SMALL_LEAF = (Fraction(436, 100), 2)  # a made-up 2-point leaf with tree 1's mean residual, 4.36 / 2 = 2.18
GAMMA_LINES = (20, 60)  # between the three gains, so each line prunes a different number of splits
PATIENCE = 10  # early stopping in the made-up example
SMALL = PALETTE[1]


def xgb_params(lam: float = 0.0, gamma: float = 0.0) -> dict:
    """XGBoost on the example: squared error, exact split search, one-split trees, learning rate 0.5."""
    return {"objective": "reg:squarederror", "tree_method": "exact", "max_depth": 1, "eta": float(BY_HAND_RATE),
            "lambda": lam, "gamma": gamma}


def leaf_output(total: Fraction, n: int, lam) -> Fraction:
    """An XGBoost leaf's output with squared-error loss: the residual sum over (points + lambda)."""
    return total / (n + Fraction(lam))


def split_gain(stump: dict, lam=0) -> Fraction:
    """The loss reduction of a split as xgboost computes it and compares with gamma: L^2/(nL + lambda) +
    R^2/(nR + lambda) - (L + R)^2/(n + lambda), without the 1/2 the XGBoost paper writes in front."""
    (left, right), (nl, nr) = stump["sum"], stump["n"]
    lam = Fraction(lam)
    return left * left / (nl + lam) + right * right / (nr + lam) - (left + right) ** 2 / (nl + nr + lam)


def xgb_tree(d: dict, start, lam: float = 0.0, gamma: float = 0.0) -> dict:
    """One xgboost tree on the 20 points, starting from the predictions `start`: its split, reported gain and
    leaf values (dumped leaf values include the learning rate)."""
    dm = xgb.DMatrix(d["x"].reshape(-1, 1).astype(float), label=d["y"], base_margin=floats(start))
    dump = xgb.train(xgb_params(lam, gamma), dm, num_boost_round=1).get_dump(with_stats=True)[0]
    split = re.search(r"\[f0<([-\d.e+]+)\].*?gain=([-\d.e+]+)", dump)
    return {"split": float(split.group(1)) if split else None, "gain": float(split.group(2)) if split else None,
            "leaves": [float(v) for v in re.findall(r"leaf=([-\d.e+]+)", dump)]}


def pruning_gamma(d: dict, start) -> float:
    """The gamma at which xgboost drops the split, found by bisection on xgboost itself."""
    lo, hi = 0.0, 1000.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if xgb_tree(d, start, gamma=mid)["split"] is not None else (lo, mid)
    return hi


def xgb_checks(d: dict, f0: Fraction, rounds: list[dict]) -> dict:
    """Leaf outputs and split gains by hand, against xgboost fitted on the same points from the same predictions."""
    starts = [[f0] * len(d["y"])] + [r["updated"] for r in rounds[:-1]]  # what each tree starts from
    rate = float(BY_HAND_RATE)
    s1 = rounds[0]["stump"]
    leaves = []
    for lam in LAMBDAS_SHOWN:
        lib = xgb_tree(d, starts[0], lam=lam)
        assert lib["split"] == float(s1["threshold"])
        for k in (0, 1):
            hand = leaf_output(s1["sum"][k], s1["n"][k], lam)
            assert abs(lib["leaves"][k] / rate - float(hand)) < 1e-6, (lam, k, lib, hand)
            leaves.append({"lam": lam, "side": k, "sum": s1["sum"][k], "n": s1["n"][k], "hand": hand,
                           "lib": lib["leaves"][k]})
    gains = []
    for k, r in enumerate(rounds):
        hand = split_gain(r["stump"])
        lib = xgb_tree(d, starts[k])
        assert lib["split"] == float(r["stump"]["threshold"]) and abs(lib["gain"] - float(hand)) < 1e-3
        cut = pruning_gamma(d, starts[k])
        kept = {g: xgb_tree(d, starts[k], gamma=g)["split"] is not None
                for g in (float(hand) / 2 + 0.01, float(hand) - 0.001, float(hand) + 0.001)}
        gains.append({"tree": k + 1, "stump": r["stump"], "hand": hand, "lib": lib["gain"], "cut": cut, "kept": kept})
    return {"leaves": leaves, "gains": gains}


def print_xgb_tables(checks: dict) -> None:
    rate = exact(BY_HAND_RATE)
    print("XGBoost on the gradient boosting example (learning rate 0.5, one-split trees, squared error, exact splits)")
    print("\nleaf outputs, tree 1 (paste as markdown); xgboost's dumped leaf includes the learning rate, so it is divided "
          f"by {rate} here:")
    rows = []
    for c in checks["leaves"]:
        side_txt = f"x {'<' if c['side'] == 0 else '>'} 10.5"
        rows.append([f"tree 1, {side_txt}", str(c["lam"]), f"{exact(c['sum'])} ÷ ({c['n']} + {c['lam']})",
                     exact(c["hand"]),
                     f"{c['lib']:.9g} ÷ {rate} = {c['lib'] / float(BY_HAND_RATE):.9g}".replace("-", "−")])
    small_sum, small_n = SMALL_LEAF
    for lam in LAMBDAS_SHOWN:
        rows.append(["made-up 2-point leaf", str(lam), f"{exact(small_sum)} ÷ ({small_n} + {lam})",
                     exact(leaf_output(small_sum, small_n, lam)), "not fitted"])
    print("\n".join(markdown(["Leaf", "λ", "Residual sum ÷ (points + λ)", "Leaf output", "xgboost (float32)"], rows)))
    ok = all(parse(r[3]) == parse(r[2].split(" ÷ ")[0]) / (int(r[2].split("(")[1].split(" + ")[0]) + int(r[1]))
             for r in rows)
    print(f"check, from the printed text alone: residual sum ÷ (points + λ) = leaf output in every row: {ok}")
    assert ok

    print("\nsplit gains at λ = 0, and where xgboost prunes each split (paste as markdown):")
    rows = []
    for g in checks["gains"]:
        s = g["stump"]
        (left, right), (nl, nr) = s["sum"], s["n"]
        terms = (f"{exact(left * left)}/{nl} + {exact(right * right)}/{nr} − {exact((left + right) ** 2)}/{nl + nr}")
        rows.append([str(g["tree"]), f"x < {exact(s['threshold'])}", f"{exact(left)}, {nl}", f"{exact(right)}, {nr}",
                     f"{terms} = {exact(g['hand'])}", exact(g["hand"] / 2), f"{g['lib']:.9g}".replace("-", "−"),
                     (f"γ > {exact(g['hand'])} (kept at {float(g['hand']) - 0.001:.3f}, gone at "
                      f"{float(g['hand']) + 0.001:.3f})")])
    print("\n".join(markdown(["Tree", "Split", "Left: residual sum, points", "Right: residual sum, points",
                              "Gain = L²/nL + R²/nR − (L + R)²/n", "With the paper's ½", "xgboost's reported gain",
                              "xgboost prunes the split once"], rows)))
    ok = True
    term = r"([\d.]+)/(\d+)"
    for r in rows:
        (a, _), (b, _) = (x.split(", ") for x in (r[2], r[3]))
        sq_l, nl, sq_r, nr, sq_p, n, result = re.fullmatch(rf"{term} \+ {term} − {term} = ([\d.]+)", r[4]).groups()
        ok &= parse(sq_l) == parse(a) ** 2 and parse(sq_r) == parse(b) ** 2 and parse(sq_p) == (parse(a) + parse(b)) ** 2
        ok &= parse(sq_l) / int(nl) + parse(sq_r) / int(nr) - parse(sq_p) / int(n) == parse(result) == 2 * parse(r[5])
    print(f"check, from the printed text alone: the squares, the gain and its half in every row: {ok}")
    assert ok
    for g in checks["gains"]:
        half, below, above = g["kept"].values()
        print(f"  tree {g['tree']}: xgboost keeps the split at γ = half the gain + 0.01: {half}; at gain − 0.001: "
              f"{below}; at gain + 0.001: {above}; bisection on xgboost puts the cut at γ = {g['cut']:.6f}")
    print("convention: xgboost's reported gain and its pruning threshold are the gain WITHOUT the ½; a split survives "
          "while its gain exceeds γ")


def early_stopping_run(d: dict, f0: Fraction) -> dict:
    """xgboost with early stopping on the example: fitted on the 20 points, watching the squared error on the 500
    held-out points (RMSE, xgboost's default metric for squared error, has the same lowest round)."""
    start = np.full(len(d["y"]), float(f0))
    dtr = xgb.DMatrix(d["x"].reshape(-1, 1).astype(float), label=d["y"], base_margin=start)
    dva = xgb.DMatrix(d["x_new"].reshape(-1, 1), label=d["y_new"], base_margin=np.full(len(d["y_new"]), float(f0)))
    ev = {}
    model = xgb.train({**xgb_params(), "eval_metric": "rmse"}, dtr, num_boost_round=MAX_TREES,
                      evals=[(dva, "validation")], early_stopping_rounds=PATIENCE, evals_result=ev, verbose_eval=False)
    mse = np.array(ev["validation"]["rmse"]) ** 2
    best = int(model.best_iteration) + 1
    return {"mse": mse, "best": best, "stop": len(mse), "before": float(np.mean((d["y_new"] - float(f0)) ** 2))}


def three_way_split() -> dict[str, int]:
    """The XGBoost page's own split sizes, as role_xgb draws them."""
    import role_xgb as rx
    import text_nb as nb
    df, _ = nb.load_subset()
    y = df["role_family"]
    train, test = nb.split_rows(y)
    fit_pos, val_pos = rx.validation_split(y, train)
    return {"fit": len(fit_pos), "validation": len(val_pos), "test": len(test), "training": len(train)}


def penalties_figure(checks: dict, rounds: list[dict]) -> None:
    """Figure 1: lambda shrinking leaf outputs (small leaves most), and gamma pruning splits whose gain is below it."""
    s1 = rounds[0]["stump"]
    gains = [g["hand"] for g in checks["gains"]]
    rc, base = font_sizes(XGB1_PX)
    lam = np.linspace(0, LAMBDA_MAX, 400)
    small_sum, small_n = SMALL_LEAF
    with plt.rc_context(rc):
        fig, (a1, a2) = new_figure(XGB1_PX, ncols=2, gridspec_kw={"width_ratios": [1.05, 1]})
        lines = [(s1["sum"][0], s1["n"][0], TREE, "-", f"tree 1, x < 10.5: {s1['n'][0]} points, sum {exact(s1['sum'][0])}"),
                 (s1["sum"][1], s1["n"][1], TREE, "--", f"tree 1, x > 10.5: {s1['n'][1]} points, sum {exact(s1['sum'][1])}"),
                 (small_sum, small_n, SMALL, "-", f"made-up {small_n}-point leaf, sum {exact(small_sum)}")]
        for total, n, color, ls, label in lines:
            a1.plot(lam, float(total) / (n + lam), color=color, ls=ls, lw=2.4, label=label)
            pts = [float(leaf_output(total, n, x)) for x in LAMBDAS_SHOWN]
            a1.scatter(LAMBDAS_SHOWN, pts, s=40, color=color, zorder=5)
        for x in LAMBDAS_SHOWN[1:]:
            a1.axvline(x, color=FAINT, lw=1, ls=":", zorder=1)
        a1.axhline(0, color=FAINT, lw=1, zorder=1)
        a1.text(1.3, 2.95, "λ = 1, the default", color=MUTED, va="top")
        a1.text(10.3, 2.95, "λ = 10", color=MUTED, va="top")
        a1.text(0.4, 2.3, f"λ = 0: {exact(leaf_output(s1['sum'][0], s1['n'][0], 0))}, as in gradient boosting",
                color=TEXT, va="bottom")
        for total, n, color in ((s1["sum"][0], s1["n"][0], TREE), (small_sum, small_n, SMALL), (s1["sum"][1], s1["n"][1], TREE)):
            v = float(leaf_output(total, n, 10))
            a1.text(10.5, v + (0.12 if v > 0 else -0.12), f"{v:.2f}".replace("-", "−"), color=color,
                    va="bottom" if v > 0 else "top")
        a1.text(19.6, 1.55, "at λ = 10 the 10-point leaves keep 1/2\nof their output, the 2-point leaf 1/6",
                ha="right", va="bottom", color=TEXT, linespacing=1.3)
        a1.set_xlim(0, LAMBDA_MAX)
        a1.set_xticks([0, 5, 10, 15, 20])
        a1.set_ylim(-3.0, 3.0)
        a1.set_yticks([-2, -1, 0, 1, 2])
        a1.set_xlabel("λ (reg_lambda)")
        a1.set_ylabel("Leaf output")
        a1.set_title("λ: leaf output = residual sum ÷ (points + λ)", loc="left")
        a1.legend(loc="lower right", frameon=False, bbox_to_anchor=(1.0, 0.0), handlelength=2.2)

        x = np.arange(len(gains))
        bars = a2.bar(x, [float(g) for g in gains], width=0.55, color=TREE, zorder=3)
        for bar, g in zip(bars, gains):
            a2.text(bar.get_x() + bar.get_width() / 2, float(g) + 1.5, exact(g), ha="center", va="bottom", color=TEXT)
        words = {GAMMA_LINES[0]: "split 3 pruned", GAMMA_LINES[1]: "splits 2, 3 pruned"}
        for gm in GAMMA_LINES:
            kept = sum(float(g) > gm for g in gains)
            assert words[gm].startswith("split 3") == (kept == 2)
            a2.axhline(gm, color=SMALL, lw=1.8, ls=(0, (5, 3)), zorder=4)
            a2.text(3.75, gm + 1.5, f"γ = {gm}:\n{words[gm]}", ha="right", va="bottom", color=SMALL, linespacing=1.3)
        a2.set_xticks(x, [f"tree {g['tree']}\nx = {exact(g['stump']['threshold'])}" for g in checks["gains"]])
        a2.set_xlim(-0.55, 3.8)
        a2.set_ylim(0, 112)
        a2.set_ylabel("Gain of the split at λ = 0")
        a2.set_title("γ: a split is pruned if its gain is below γ", loc="left")
        a2.grid(axis="x", visible=False)

        fig.suptitle(f"XGBoost's two penalties, on the gradient boosting example ({N_POINTS} made-up points)",
                     x=0.01, y=0.985, ha="left").set_in_layout(False)
        fig.text(0.01, 0.935, "gain = L²/(nL + λ) + R²/(nR + λ) − (L + R)²/(n + λ), L and R the residual sums on each "
                 "side: the form xgboost compares with γ", ha="left", va="top", color=MUTED, fontsize=base)
        fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=2.0)
        print(f"\nxgb_concept_1: left panel λ from 0 to {LAMBDA_MAX}, marked at {', '.join(map(str, LAMBDAS_SHOWN))}; "
              f"right panel λ = 0, γ lines at {', '.join(map(str, GAMMA_LINES))}; learning rate {exact(BY_HAND_RATE)}, "
              "depth 1")
        report_text(fig, XGB1_PX)
        save_inline(fig, "xgb_concept_1", XGB1_PX)


def early_stopping_figure(es: dict, split: dict[str, int]) -> None:
    """Figure 2: the patience rule on a validation curve, and the three sets on this page's postings."""
    mse, best, stop = es["mse"], es["best"], es["stop"]
    rounds = np.arange(1, stop + 1)
    rc, base = font_sizes(XGB2_PX)
    with plt.rc_context(rc):
        fig, (a1, a2) = new_figure(XGB2_PX, ncols=2, gridspec_kw={"width_ratios": [1.45, 1]})
        a1.axvspan(best + 0.5, stop + 0.5, color=SMALL, alpha=0.13, lw=0, zorder=1)
        a1.axhline(mse[best - 1], color=FAINT, lw=1, ls=":", zorder=1)
        a1.plot(rounds, mse, color=POINT, lw=2.0, marker="o", ms=5, zorder=3)
        a1.scatter([best], [mse[best - 1]], s=260, marker="*", color=TEXT, zorder=5)
        count_y = max(mse[best:stop]) + 0.06  # the count, one number per round, in a row above the curve
        for k in range(1, PATIENCE + 1):
            a1.text(best + k, count_y, str(k), ha="center", va="bottom", color=SMALL)
        a1.axvline(stop, color=SMALL, lw=1.8, zorder=2)
        a1.annotate(f"kept: round {best}, the lowest\n({mse[best - 1]:.4f})", xy=(best, mse[best - 1]),
                    xytext=(best - 6.2, 1.12), color=TEXT, va="center",
                    arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1})
        a1.text(stop - 0.3, 2.42, f"training stops:\nround {stop}", ha="right", va="top", color=SMALL)
        a1.text((best + stop) / 2 + 0.5, count_y + 0.1, f"{PATIENCE} rounds with\nno new lowest", ha="center",
                va="bottom", color=SMALL, linespacing=1.3)
        a1.set_xlim(0.3, stop + 1.3)
        a1.set_xticks([1, 5, 10, best, 15, 20, stop])
        a1.set_ylim(1.0, 2.55)
        a1.set_xlabel("Round (one tree per round)")
        a1.set_ylabel(f"Validation mean squared error\n({N_HELD_OUT} made-up points)")
        a1.set_title(f"Early stopping, patience {PATIENCE} (the made-up example)", loc="left")
        a1.spines["bottom"].set_bounds(0.3, stop + 1)

        a2.axis("off")
        a2.set_xlim(0, 10)
        a2.set_ylim(-0.5, 10.5)
        total = split["fit"] + split["validation"] + split["test"]
        unit = 8.6 / total  # bar height per posting, leaving a gap between training and test
        x0, w = 2.0, 1.6
        y = 0.0
        parts = [("fit", PALETTE[0], f"{split['fit']}: the trees are\nfitted on these"),
                 ("validation", SMALL, f"{split['validation']}: early stopping\nwatches the loss here")]
        for name, color, text in parts:
            h = split[name] * unit
            a2.add_patch(plt.Rectangle((x0, y), w, h, color=color, lw=0))
            a2.text(x0 + w + 0.3, y + h / 2, text, va="center", color=TEXT, linespacing=1.3)
            y += h
        top_train = y
        y += 0.9
        h = split["test"] * unit
        a2.add_patch(plt.Rectangle((x0, y), w, h, color=GHOST, lw=0))
        a2.text(x0 + w + 0.3, y + h / 2, f"{split['test']}: set apart, scored\nonce at the end", va="center",
                color=TEXT, linespacing=1.3)
        for (lo, hi), label in (((0, top_train), f"{split['training']}\ntraining"), ((y, y + h), f"{split['test']}\ntest")):
            a2.plot([x0 - 0.25, x0 - 0.45, x0 - 0.45, x0 - 0.25], [lo, lo, hi, hi], color=MUTED, lw=1.4)
            a2.text(x0 - 0.6, (lo + hi) / 2, label, ha="right", va="center", color=MUTED, linespacing=1.3)
        a2.text(0.0, -0.45, f"then refitted on all {split['training']} for the kept\nnumber of rounds", va="top",
                color=MUTED, linespacing=1.3)
        a2.set_title("The three sets on this page's postings", loc="left")

        fig.suptitle(f"XGBoost's early stopping: stop after {PATIENCE} rounds with no new lowest validation loss",
                     x=0.01, y=0.985, ha="left").set_in_layout(False)
        fig.text(0.01, 0.935, f"After each round, count the rounds since the lowest validation loss so far; a new "
                 f"lowest resets the count to 0.\nWhen the count reaches the patience, {PATIENCE} here, training stops, "
                 "and the model keeps the trees up to the lowest round.", ha="left", va="top", color=MUTED,
                 fontsize=base, linespacing=1.3)
        fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=2.0)
        print(f"\nxgb_concept_2: left panel learning rate {exact(BY_HAND_RATE)}, depth 1, λ = 0, γ = 0, patience "
              f"{PATIENCE}; best round {best} (validation MSE {mse[best - 1]:.4f}), training stops at round {stop} "
              f"(validation MSE {mse[stop - 1]:.4f}); round 1 {mse[0]:.4f}; before any tree {es['before']:.4f}; "
              f"rounds {best + 1} to {stop}: " + ", ".join(f"{mse[k]:.4f}" for k in range(best, stop)) + ". "
              f"Right panel: fit {split['fit']}, validation {split['validation']}, test {split['test']} "
              f"(this page's postings, from role_xgb.validation_split)")
        rows = [[str(r), f"**{mse[r - 1]:.4f}**" if r == best else f"{mse[r - 1]:.4f}", str(r - best)]
                for r in range(best, stop + 1)]
        print(f"early stopping, rounds {best} to {stop} (paste as markdown; bold = the lowest, the round kept):")
        print("\n".join(markdown(["Round", "Validation mean squared error", "Rounds since the lowest"], rows)))
        assert all(mse[r - 1] > mse[best - 1] for r in range(best + 1, stop + 1)) and stop - best == PATIENCE
        report_text(fig, XGB2_PX)
        save_inline(fig, "xgb_concept_2", XGB2_PX)


def xgboost_figures(d: dict) -> None:
    f0, rounds = boost_by_hand(d)
    checks = xgb_checks(d, f0, rounds)
    print_xgb_tables(checks)
    es = early_stopping_run(d, f0)
    held = staged_errors(d)[2][float(BY_HAND_RATE)]
    assert abs(es["mse"][es["best"] - 1] - held[es["best"] - 1]) < 1e-4  # xgboost at lambda 0 is gradient boosting
    penalties_figure(checks, rounds)
    early_stopping_figure(es, three_way_split())


# ---------------------------------------------------------------- pages, in order

PAGES = [("Gradient Boosting", gradient_boosting_figures), ("XGBoost", xgboost_figures)]


def main() -> None:
    apply_style()
    d = made_up_data()
    for page, draw in PAGES:
        print(f"=== {page}")
        draw(d)


if __name__ == "__main__":
    main()
