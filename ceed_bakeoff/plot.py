"""Draw a machine's rows: throughput against unknowns per process, a panel per degree.

    pixi run --as-is \\
        python ceed_bakeoff/plot.py --machine m3pro --problem 5

Two rows of panels: the rate inside conjugate gradients and the rate of the
operator alone; a line per code. Writes results/<machine>/bp<N>.png, with --dg dg-bp<N>.png. Where a
code has several rows for one size, the fastest counts.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import harness  # noqa: E402

#: How a problem is called, by its functions.
NAMES = {"cg": "BP", "dg": "DG-BP"}
#: The two rates of a row, with the label of their panels.
RATES = {"solve_rate": "in CG", "apply_rate": "operator alone"}
#: Okabe and Ito's colours, which stay apart for colour-blind readers; a marker per code too.
STYLES = {
    "mfem": ("#0072B2", "o"),
    "mfem-ceed": ("#56B4E9", "s"),
    "dealii": ("#D55E00", "D"),
    "fenicsx": ("#CC79A7", "v"),
    "dolfinx-ukri": ("#E69F00", "P"),
    "jitsem": ("#000000", "*"),
}


def curves(
    rows: list[dict], problem: int, rate: str, space: str = "cg"
) -> dict[int, dict[str, list[tuple]]]:
    """Per degree and code, the points (unknowns per process, rate) by size.

    A row without this rate is left out; of several rows at one size the
    fastest stays.
    """
    best: dict[tuple, float] = {}
    for row in rows:
        if (row["problem"], row["space"]) != (problem, space) or row[rate] == "":
            continue
        key = (row["degree"], row["code"], row["unknowns"] / row["processes"])
        best[key] = max(best.get(key, 0.0), row[rate])
    found: dict[int, dict[str, list[tuple]]] = {}
    for (degree, code, size), value in sorted(best.items()):
        found.setdefault(degree, {}).setdefault(code, []).append((size, value))
    return found


def draw(rows: list[dict], problem: int, title: str, path: Path, space: str = "cg") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    drawn = {rate: curves(rows, problem, rate, space) for rate in RATES}
    degrees = sorted({degree for by_degree in drawn.values() for degree in by_degree})
    if not degrees:
        raise ValueError(f"no rows of {NAMES[space]}{problem}")
    figure, panels = plt.subplots(
        len(RATES),
        len(degrees),
        figsize=(max(3.2 * len(degrees) + 1, 7.5), 6.4),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for across, (rate, label) in enumerate(RATES.items()):
        for along, degree in enumerate(degrees):
            panel = panels[across][along]
            for code, points in drawn[rate].get(degree, {}).items():
                colour, marker = STYLES[code]
                sizes, values = zip(*points, strict=True)
                panel.plot(sizes, values, color=colour, marker=marker, markersize=4, label=code)
            panel.set_xscale("log")
            panel.set_yscale("log")
            panel.grid(True, which="both", linewidth=0.3, alpha=0.5)
            if across == 0:
                panel.set_title(f"degree {degree}")
            if across == len(RATES) - 1:
                panel.set_xlabel("unknowns per process")
            if along == 0:
                panel.set_ylabel(f"unknowns x steps / s, {label}")
    names, handles = {}, []
    for panel in panels.flat:
        for handle, name in zip(*panel.get_legend_handles_labels(), strict=True):
            names.setdefault(name, handle)
    handles = [names[code] for code in STYLES if code in names]
    figure.legend(handles, [handle.get_label() for handle in handles], loc="lower center", ncol=7)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--machine", required=True, help="a file name in machines/")
    parser.add_argument("--problem", type=int, default=5, choices=range(1, 7))
    parser.add_argument("--dg", action="store_true", help="the problems on discontinuous functions")
    parser.add_argument("--rows", type=Path, help="another table than the machine's rows.csv")
    parser.add_argument("--out", type=Path, help="another file than bp<N>.png beside the table")
    arguments = parser.parse_args()
    where = harness.machine(arguments.machine)
    table = arguments.rows or harness.HERE / "results" / where.name / "rows.csv"
    rows = harness.read(table)
    space = "dg" if arguments.dg else "cg"
    name = f"{NAMES[space]}{arguments.problem}"
    path = arguments.out or table.parent / f"{name.lower()}.png"
    title = f"{name} on {where.name}, {where.processes} processes"
    draw(rows, arguments.problem, title, path, space)
    print(path)


if __name__ == "__main__":
    main()
