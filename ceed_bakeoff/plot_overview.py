"""Draw every problem of a machine's rows in one figure: throughput against degree.

    pixi run --as-is \\
        python ceed_bakeoff/plot_overview.py \\
        --machine cloud-xeon

A panel per problem (BP1 to BP6, then the ones on discontinuous functions), a line per
code: the rate inside conjugate gradients (solid) and of the operator alone (dotted), each
the fastest of the code's rows with at least ``--least`` (5e4) unknowns on each process,
where the rates no longer depend on the size. Writes results/<machine>/overview.png.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import harness  # noqa: E402
import plot  # noqa: E402

#: The two rates of a row, with the dash of their lines.
DASHES = {"solve_rate": "-", "apply_rate": ":"}


def by_degree(rows: list[dict], rate: str, least: float) -> dict[tuple, dict[str, list[tuple]]]:
    """Per (space, problem) and code, the points (degree, the fastest rate of rows that large)."""
    best: dict[tuple, float] = {}
    for row in rows:
        if row[rate] == "" or row["unknowns"] / row["processes"] < least:
            continue
        key = (row["space"], row["problem"], row["code"], row["degree"])
        best[key] = max(best.get(key, 0.0), row[rate])
    found: dict[tuple, dict[str, list[tuple]]] = {}
    for (space, problem, code, degree), value in sorted(best.items()):
        found.setdefault((space, problem), {}).setdefault(code, []).append((degree, value))
    return found


def draw(rows: list[dict], title: str, path: Path, least: float = 5e4) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    drawn = {rate: by_degree(rows, rate, least) for rate in DASHES}
    problems = sorted(drawn["solve_rate"])
    if not problems:
        raise ValueError(f"no rows with {least:.0e} unknowns on each process")
    columns = min(len(problems), 4)
    lines = -(-len(problems) // columns)
    figure, panels = plt.subplots(
        lines,
        columns,
        figsize=(3.4 * columns, 3.1 * lines + 0.8),
        sharey=True,
        squeeze=False,
    )
    for panel in panels.flat[len(problems) :]:
        panel.set_visible(False)
    for panel, (space, problem) in zip(panels.flat, problems, strict=False):
        for rate, dash in DASHES.items():
            for code, points in drawn[rate].get((space, problem), {}).items():
                colour, marker = plot.STYLES[code]
                degrees, values = zip(*points, strict=True)
                panel.plot(
                    degrees,
                    values,
                    color=colour,
                    marker=marker,
                    markersize=4,
                    linestyle=dash,
                    label=code if rate == "solve_rate" else None,
                )
        panel.set_yscale("log")
        panel.set_title(f"{plot.NAMES[space]}{problem}")
        panel.set_xlabel("degree")
        panel.grid(True, which="both", linewidth=0.3, alpha=0.5)
    for line in panels:
        line[0].set_ylabel("unknowns x steps / s")
    names = {}
    for panel in panels.flat:
        for handle, name in zip(*panel.get_legend_handles_labels(), strict=True):
            names.setdefault(name, handle)
    handles = [names[code] for code in plot.STYLES if code in names]
    figure.legend(handles, [handle.get_label() for handle in handles], loc="lower center", ncol=7)
    figure.suptitle(f"{title}\nsolid: in conjugate gradients; dotted: the operator alone")
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--machine", required=True, help="a file name in machines/")
    parser.add_argument("--least", type=float, default=5e4, help="unknowns on each process")
    arguments = parser.parse_args()
    where = harness.machine(arguments.machine)
    folder = harness.HERE / "results" / where.name
    rows = harness.read(folder / "rows.csv")
    title = (
        f"The bake-off on {where.name}, {where.processes} processes, "
        f"at least {arguments.least:.0e} unknowns on each"
    )
    draw(rows, title, folder / "overview.png", arguments.least)
    print(folder / "overview.png")


if __name__ == "__main__":
    main()
