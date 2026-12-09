"""Draw a scaling series of a machine's rows: throughput per process against processes.

    pixi run --as-is \\
        python ceed_bakeoff/plot_scaling.py --machine lumi \\
        --problem 5 --per-process 3e5
    ... --unknowns 3e7

The rows are those of ``run.py --processes N`` at several N. ``--per-process`` takes the
rows with about that many unknowns on each process (a weak series: the problem grows with
the processes), ``--unknowns`` those with about that many in all (a strong series). "About"
is within a factor ``--within`` (1.5), since each program picks its own cell counts. A panel
per degree, a line per code; the rate is divided by the processes, so a code that scales
is a level line. Writes results/<machine>/bp<N>-weak.png or -strong.png, with --dg
dg-bp<N>-...; where a code has several rows at one process count, the fastest counts.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import harness  # noqa: E402
import plot  # noqa: E402


def series(
    rows: list[dict],
    problem: int,
    space: str,
    rate: str,
    size: float,
    per_process: bool,
    within: float = 1.5,
) -> dict[int, dict[str, list[tuple]]]:
    """Per degree and code, the points (processes, rate per process) of the series.

    ``size`` is the unknowns on each process (``per_process``) or in all; a row belongs
    when its own is within the factor ``within`` of it.
    """
    best: dict[tuple, float] = {}
    for row in rows:
        if (row["problem"], row["space"]) != (problem, space) or row[rate] == "":
            continue
        own = row["unknowns"] / row["processes"] if per_process else row["unknowns"]
        if not size / within <= own <= size * within:
            continue
        key = (row["degree"], row["code"], row["processes"])
        best[key] = max(best.get(key, 0.0), row[rate] / row["processes"])
    found: dict[int, dict[str, list[tuple]]] = {}
    for (degree, code, processes), value in sorted(best.items()):
        found.setdefault(degree, {}).setdefault(code, []).append((processes, value))
    return found


def draw(drawn: dict[str, dict], title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    degrees = sorted({degree for by_degree in drawn.values() for degree in by_degree})
    if not degrees:
        raise ValueError("no rows in this series")
    figure, panels = plt.subplots(
        len(plot.RATES),
        len(degrees),
        figsize=(max(3.2 * len(degrees) + 1, 7.5), 6.4),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for across, (rate, label) in enumerate(plot.RATES.items()):
        for along, degree in enumerate(degrees):
            panel = panels[across][along]
            for code, points in drawn[rate].get(degree, {}).items():
                colour, marker = plot.STYLES[code]
                counts, values = zip(*points, strict=True)
                panel.plot(
                    counts,
                    values,
                    color=colour,
                    marker=marker,
                    markersize=4,
                    label=code,
                )
            panel.set_xscale("log", base=2)
            panel.set_yscale("log")
            panel.grid(True, which="both", linewidth=0.3, alpha=0.5)
            if across == 0:
                panel.set_title(f"degree {degree}")
            if across == len(plot.RATES) - 1:
                panel.set_xlabel("processes")
            if along == 0:
                panel.set_ylabel(f"unknowns x steps / s per process,\n{label}")
    names = {}
    for panel in panels.flat:
        for handle, name in zip(*panel.get_legend_handles_labels(), strict=True):
            names.setdefault(name, handle)
    handles = [names[code] for code in plot.STYLES if code in names]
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
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--per-process", type=float, help="a weak series: unknowns on each process")
    kind.add_argument("--unknowns", type=float, help="a strong series: unknowns in all")
    parser.add_argument("--within", type=float, default=1.5, help="the factor a row may be off by")
    arguments = parser.parse_args()
    where = harness.machine(arguments.machine)
    folder = harness.HERE / "results" / where.name
    rows = harness.read(folder / "rows.csv")
    space = "dg" if arguments.dg else "cg"
    name = f"{plot.NAMES[space]}{arguments.problem}"
    weak = arguments.per_process is not None
    size = arguments.per_process if weak else arguments.unknowns
    drawn = {
        rate: series(rows, arguments.problem, space, rate, size, weak, arguments.within)
        for rate in plot.RATES
    }
    path = folder / f"{name.lower()}-{'weak' if weak else 'strong'}.png"
    what = f"about {size:.0e} unknowns " + ("on each process" if weak else "in all")
    draw(drawn, f"{name} on {where.name}, {what}", path)
    print(path)


if __name__ == "__main__":
    main()
