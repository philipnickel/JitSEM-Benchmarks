"""Draw a sweep's rows (``sweep.py``) beside this machine's reference rows: unknowns per second
per core of a conjugate-gradient step against unknowns, both logarithmic.

    python draw.py outputs/<date>/<time>        # every degree of the sweep
    python draw.py outputs/<date>/<time> 4      # p = 4 only

Reads every ``row.json`` under the folder, and the reference rows of the same problem on the
same processes at the same degrees and levels (``common.reference``), and writes into the
folder ``rows.csv``, the sweep's rows, and ``<problem>.png``: one seaborn lineplot, a colour per
framework, a marker and dash per degree.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent))
from common import reference, rows  # noqa: E402

#: The frameworks' names in a picture.
NAMES = {
    "jitsem-occa": "JitSEM",
    "mfem-cpu": "MFEM",
    "mfem-ceed-cpu": "MFEM-LibCEED",
    "dealii-cpu": "Deal.II",
    "exadg-cpu": "ExaDG",
}

#: The frameworks in the order the picture's colours go to them: a framework added later goes
#: last, so that the others keep theirs.
COLOURED = ["Deal.II", "JitSEM", "MFEM", "MFEM-LibCEED", "ExaDG"]


def draw(folder: Path, degrees: list[int] | None = None) -> Path:
    """The picture of the sweep in ``folder`` and its table, of ``degrees`` only if given; the
    picture's path."""
    folder = Path(folder)
    swept = rows(folder)
    if degrees:
        swept = swept[swept["degree"].isin(degrees)]
    if swept.empty:
        raise SystemExit(f"no row.json under {folder}")
    swept.to_csv(folder / "rows.csv", index=False)
    problem, ranks = swept["problem"].iloc[0], int(swept["ranks"].iloc[0])
    swept["framework"] = swept["code"] + "-" + swept["device"]
    kept = reference(problem)
    kept = kept[kept["ranks"] == ranks].assign(framework=kept["code"] + "-" + kept["device"])
    kept = kept[~kept["framework"].isin(swept["framework"])]
    found = pd.concat([swept, kept], ignore_index=True)
    # The reference rows at the sweep's own points: its degrees and levels.
    points = set(zip(swept["degree"], swept["level"], strict=True))
    at = [(d, s) in points for d, s in zip(found["degree"], found["level"], strict=True)]
    found = found[at].sort_values("unknowns")
    found["p"] = found["degree"].astype(int)
    found["framework"] = found["framework"].map(lambda name: NAMES.get(name, name))

    # A solve (the DG Poisson problem) or a step of conjugate gradients (the bake-off problems).
    solving = "solve_rate" in found and found["solve_rate"].notna().all()
    sns.set_theme()
    figure, ax = plt.subplots()
    # Every framework named, in the same order: the same colour in every picture, also where
    # some are missing (the DG problems).
    every = [*COLOURED, *sorted(set(found["framework"]) - set(COLOURED))]
    colours = dict(zip(every, sns.color_palette(n_colors=len(every)), strict=True))
    order = [name for name in every if name in set(found["framework"])]
    sns.lineplot(
        data=found,
        x="unknowns",
        y="solve_rate" if solving else "rate_per_core",
        hue="framework",
        hue_order=order,
        palette={name: colours[name] for name in order},
        style="p",
        markers=True,
        ax=ax,
    )
    ax.set(xscale="log", yscale="log")
    ax.set_xlabel("unknowns")
    per = f"/ second ({ranks} processes)" if solving else "x steps / second / core"
    ax.set_ylabel(f"unknowns {'solved ' if solving else ''}{per}")
    what = "solve with multigrid" if solving else "conjugate gradients"
    ax.set_title(f"{problem.upper()}, {what}, {swept['processor'].iloc[0]}")
    figure.tight_layout()
    path = folder / f"{problem}.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


if __name__ == "__main__":
    print(draw(Path(sys.argv[1]), [int(word) for word in sys.argv[2:]]))
