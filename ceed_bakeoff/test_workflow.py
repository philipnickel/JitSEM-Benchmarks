"""The Snakefile and the job it runs: what a study asks for, and one tiny study from end to end."""

import json
import os
import re
import subprocess
import sys

import pytest

import harness
import job

SNAKEFILE = harness.HERE / "Snakefile"
ROW = {
    "machine": "tigerlake",
    "code": "mfem",
    "version": "4.10.0 b_3",
    "problem": 1,
    "space": "cg",
    "degree": 2,
    "points": 3,
    "cells": 64,
    "unknowns": 729,
    "processes": 4,
    "repeats": 1,
    "iterations": 32,
    "seconds_per_iteration": 1e-5,
    "solve_rate": 7.29e7,
    "apply_seconds": 8e-6,
    "apply_rate": 9.1e7,
    "differs": "",
}


def snakemake(*words: str, folder) -> str:
    """What Snakemake prints for the bake-off's Snakefile, started in ``folder``."""
    done = subprocess.run(
        [sys.executable, "-m", "snakemake", "-s", str(SNAKEFILE), *words],
        capture_output=True,
        text=True,
        cwd=folder,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout + done.stderr


def jobs(printed: str) -> dict[str, int]:
    """The job counts of a dry run, by rule."""
    table = printed.split("Job stats:")[1]
    return {name: int(count) for name, count in re.findall(r"^(\w+)\s+(\d+)$", table, re.M)}


def test_a_case_writes_its_row_with_the_commit_and_the_time(tmp_path, monkeypatch):
    asked = []

    def measure(name, what, where, repeats):
        asked.append((name, what, where.name, repeats))
        return dict(ROW)

    monkeypatch.setattr(harness, "measure", measure)
    monkeypatch.setattr(harness, "commit", lambda: "abcdef012")
    monkeypatch.setattr(job, "busy", lambda: 12.5)
    out = tmp_path / "rows" / "row.json"
    job.main(
        "--machine tigerlake --code mfem --problem 1 --degree 2 --nodes 1e3 --repeats 1".split()
        + ["--out", str(out)]
    )
    assert asked == [("mfem", harness.Case(1, 2, 1e3), "tigerlake", 1)]
    row = json.loads(out.read_text())
    # Another code's row does not depend on jitsem: it names no commit.
    assert row["jitsem_commit"] == ""
    assert row["busy_before"] == 12.5
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", row["measured"])
    assert set(row) == set(harness.STUDY_COLUMNS)


def test_a_study_table_is_read_back(tmp_path):
    row = {
        **ROW,
        "jitsem_commit": "0123456789"[:9],
        "measured": "2026-12-05T12:00:00+00:00",
    }
    row |= {"busy_before": 1.5, "temperature_before": 52.0, "cooled_seconds": 4.0}
    harness.append([row], tmp_path / "rows.csv", harness.STUDY_COLUMNS)
    assert harness.read(tmp_path / "rows.csv") == [row]


@pytest.mark.parametrize("machine", ["tigerlake", "m3pro"])
def test_the_bp1_study_is_every_size_at_every_degree_with_every_code(tmp_path, machine):
    profile = harness.HERE / "profiles" / machine
    # --config on the command line takes the place of the profile's, so the machine is said again.
    words = ["--config", f"machine={machine}", f"results={tmp_path}"]
    printed = snakemake("--profile", str(profile), *words, "-n", folder=tmp_path)
    assert jobs(printed) == {
        "case": 2 * 3 * 4,
        "table": 1,
        "picture": 1,
        "all": 1,
        "total": 27,
    }
    # A row's file says what it is of: jitsem built from source its commit, a package its version.
    jitsem = harness.commit() or harness.version("jitsem").replace(" ", "-")
    assert f"{tmp_path}/{machine}/bp1/rows/jitsem@{jitsem}/p4-n3e5-r4.json" in printed
    mfem = harness.version("mfem").replace(" ", "-")
    assert f"{tmp_path}/{machine}/bp1/rows/mfem@{mfem}/p2-n3e6-r4.json" in printed


def test_a_case_started_by_snakemake_keeps_one_thread_per_process(tmp_path, monkeypatch):
    """Snakemake sets the thread variables to the rule's threads: the programs must not see that."""
    seen = {}

    def measure(name, what, where, repeats):
        seen.update({name: os.environ[name] for name in job.THREADS})
        return dict(ROW)

    for name in job.THREADS:
        monkeypatch.setenv(name, "4")
    monkeypatch.setattr(harness, "measure", measure)
    monkeypatch.setattr(job, "busy", lambda: 0.0)
    words = "--machine tigerlake --code mfem --problem 1 --degree 2 --nodes 1e3"
    job.main([*words.split(), "--out", str(tmp_path / "row.json")])
    assert seen == dict.fromkeys(job.THREADS, "1")


def test_the_thread_variables_are_the_environments():
    manifest = (harness.ROOT / "pixi.toml").read_text()
    assert set(job.THREADS) == set(re.findall(r"^(\w+_THREADS) = \"1\"$", manifest, re.M))


def test_the_load_of_the_machine_is_a_share_of_its_processors():
    assert 0.0 <= job.busy(0.05) <= 100.0


def test_every_machine_file_has_a_profile_that_names_it():
    for path in (harness.HERE / "machines").glob("*.toml"):
        profile = harness.HERE / "profiles" / path.stem / "config.yaml"
        assert f"- machine={path.stem}\n" in profile.read_text()


def test_a_code_without_the_problem_is_left_out(tmp_path):
    study = tmp_path / "study.yaml"
    study.write_text(
        "study: s\nproblem: 1\ndg: false\ndegrees: [2]\nnodes: ['1e3']\n"
        "codes: [mfem, dolfinx-ukri]\nrepeats: 1\n"
    )
    printed = snakemake(
        "--configfile", str(study), "--config", "machine=tigerlake", f"results={tmp_path}",
        "-n", "--cores", "4", folder=tmp_path,
    )  # fmt: skip
    assert jobs(printed)["case"] == 1


def test_a_tiny_study_runs_to_its_table_and_picture(tmp_path):
    """mfem-bps on 4 processes, twice 729 unknowns: no timing is looked at."""
    study = tmp_path / "study.yaml"
    study.write_text(
        "study: tiny\nproblem: 1\ndg: false\ndegrees: [2]\nnodes: ['7e2', '1e3']\n"
        "codes: [mfem]\nrepeats: 1\n"
    )
    words = [
        "--configfile",
        str(study),
        "--config",
        "machine=tigerlake",
        f"results={tmp_path}",
    ]
    snakemake(*words, "--cores", "4", "--resources", "timing=1", folder=tmp_path)
    folder = tmp_path / "tigerlake" / "tiny"
    rows = harness.read(folder / "rows.csv")
    assert [row["code"] for row in rows] == ["mfem", "mfem"]
    assert [row["unknowns"] for row in rows] == sorted(row["unknowns"] for row in rows)
    assert all(row["jitsem_commit"] == "" for row in rows)
    assert all(row["iterations"] == 32 and row["processes"] == 4 for row in rows)
    assert (folder / "bp1.png").stat().st_size > 0
    # Nothing is left to do: a case that has its row is not run again.
    assert "Nothing to be done" in snakemake(*words, "--cores", "4", "-n", folder=tmp_path)
    # With jitsem added, only jitsem's cases are left: mfem's rows are kept.
    study.write_text(study.read_text().replace("[mfem]", "[mfem, jitsem]"))
    assert jobs(snakemake(*words, "--cores", "4", "-n", folder=tmp_path))["case"] == 2
