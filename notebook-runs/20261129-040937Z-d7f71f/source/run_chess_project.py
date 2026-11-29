"""Execute a chess project notebook, archive its results, and publish a new Git branch.

Usage: python run_chess_project.py project.ipynb
Run with the same Python environment as the notebook. Requires nbclient and ipykernel.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from uuid import uuid4

import nbformat
from nbclient import NotebookClient


PUSH_URL = "https://github.com/BrennanPS/math637-chess-project.git"


# This cell is appended in memory and removed before saving the executed notebook.
# Export directly from Section 5 selections so the copied files match the figures.
EXPORT = """
from pathlib import Path as _Path
import shutil as _shutil
import pandas as pd
_out = _Path(_RESULT_FOLDER)
_models = _out / "models"
_tables = _out / "results"
_models.mkdir()
_tables.mkdir()
_copied = {}
_entries = []
for _family, _picks, _column in [
    ("Logistic", logistic_picks, "model_path"), ("deep", deep_picks, "weights_path")
]:
    for _row in _picks.to_dict("records"):
        _src = _Path(_row[_column]).resolve()
        _model = _row.get("backbone", _family)
        if _src not in _copied:
            _name = f"{len(_copied)+1:03d}_{_model}_{_row['source']}_{_row['selected_by']}{_src.suffix}"
            _dest = _models / _name
            _shutil.copy2(_src, _dest)
            _copied[_src] = _dest.relative_to(_out).as_posix()
        _entry = {k: v for k, v in _row.items() if k != _column}
        _entries.append(dict(_entry, model=_model, file=_copied[_src]))
pd.DataFrame(_entries).to_csv(_models / "finalists.csv", index=False)
# Summary tables and small BMF factor arrays; per-position prediction caches stay local.
for _file in sorted(RUN.iterdir()):
    if _file.suffix in {".parquet", ".npz"} and not _file.name.startswith(("pred_", "logistic_pred_")):
        _shutil.copy2(_file, _tables / _file.name)
pd.read_parquet(RUN / "final_comparison.parquet").to_csv(_tables / "final_comparison.csv", index=False)
for _name in ("processed_counts", "tradeoff"):
    _table = globals().get(_name)
    if isinstance(_table, pd.DataFrame):
        _table.to_csv(_tables / f"{_name}.csv", index=(_name == "tradeoff"))
"""


def find_git():
    executable = shutil.which("git")
    if executable:
        return executable
    for key in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        if os.environ.get(key):
            for relative in ("Git/cmd/git.exe", "Programs/Git/cmd/git.exe"):
                candidate = Path(os.environ[key]) / relative
                if candidate.is_file():
                    return str(candidate)
    sys.exit("Git not found. Install Git for Windows and restart VS Code.")


def git(folder, *args, env=None, stdin=None):
    return subprocess.run(
        [find_git(), *args], cwd=folder, env=env, input=stdin, text=True,
        stdout=subprocess.PIPE, check=True,
    ).stdout.strip()


def publish(root, output, branch, base, status):
    # A private index preserves the user's current branch and staging area.
    with tempfile.TemporaryDirectory() as temp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(temp) / "index"))
        git(root, "read-tree", base, env=env)
        git(root, "add", "-f", "--", output.relative_to(root).as_posix(), env=env)
        tree = git(root, "write-tree", env=env)
        commit = git(root, "commit-tree", tree, "-p", base,
                     "-m", f"Chess notebook run ({status}): {branch}", env=env)
    git(root, "branch", branch, commit)
    print(f"Saved local branch: {branch}", flush=True)
    print(f"If upload fails, retry: git push {PUSH_URL} {branch}", flush=True)
    git(root, "push", PUSH_URL, f"refs/heads/{branch}:refs/heads/{branch}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path, nargs="?", default=Path(__file__).resolve().parent / "project.ipynb")
    parser.add_argument("--no-push", action="store_true", help="Save results locally without publishing")
    args = parser.parse_args()
    source = args.notebook.resolve(strict=True)
    project = source.parent
    find_git()
    try:
        root = Path(git(project, "rev-parse", "--show-toplevel")).resolve()
        base = git(root, "rev-parse", "--verify", "HEAD")
        if not args.no_push:
            git(root, "var", "GIT_AUTHOR_IDENT")
            git(root, "var", "GIT_COMMITTER_IDENT")
            git(root, "ls-remote", PUSH_URL)
    except subprocess.CalledProcessError as exc:
        print(f"Git preflight failed: {exc}", file=sys.stderr)
        return 1

    started = datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%d-%H%M%SZ") + "-" + uuid4().hex[:6]
    branch = "runs/" + run_id
    output = root / "notebook-runs" / run_id
    output.mkdir(parents=True)
    print(f"Results: {output}\nRepository: {PUSH_URL}\nBranch: {branch}", flush=True)
    # Include the actual project modules, even when there are uncommitted local edits.
    sources = output / "source"
    sources.mkdir()
    for name in ("advanced_models", "bmf", "data_preprocessing", "data_visualization",
                 "k_means", "logistic_regression", "model_evaluation", "model_training", "pca"):
        module = project / f"{name}.py"
        if module.exists():
            shutil.copy2(module, sources / module.name)
    shutil.copy2(Path(__file__), sources / "run_chess_project.py")
    nb = nbformat.read(source, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            cell.metadata.pop("execution", None)
    original_count = len(nb.cells)
    nb.cells.append(nbformat.v4.new_code_cell(f"_RESULT_FOLDER = {str(output)!r}\n" + EXPORT))
    stage = "notebook"
    status = "completed"
    error = None
    timer = time.perf_counter()
    notebook_seconds = None

    def cell_start(cell, cell_index, **kwargs):
        nonlocal stage, notebook_seconds
        if cell_index == original_count:
            notebook_seconds = time.perf_counter() - timer
            stage = "result export"
        elif cell.cell_type == "code":
            print(f"Cell {cell_index + 1}/{original_count}", flush=True)

    try:
        # Temporary kernelspec launches the exact interpreter used to run this script.
        with tempfile.TemporaryDirectory() as temp:
            spec = Path(temp) / "kernels" / "chess-run"
            spec.mkdir(parents=True)
            (spec / "kernel.json").write_text(json.dumps({
                "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "Chess project run", "language": "python",
            }), encoding="utf-8")
            old = os.environ.get("JUPYTER_PATH")
            os.environ["JUPYTER_PATH"] = temp + (os.pathsep + old if old else "")
            try:
                client = NotebookClient(nb, kernel_name="chess-run", timeout=None,
                                        allow_errors=False, on_cell_start=cell_start)
                client.execute(cwd=str(project))
            finally:
                if old is None:
                    os.environ.pop("JUPYTER_PATH", None)
                else:
                    os.environ["JUPYTER_PATH"] = old
    except Exception as exc:
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        print(error, file=sys.stderr)
    elapsed = time.perf_counter() - timer
    nb.cells.pop()
    nbformat.write(nb, output / "executed.ipynb")
    summary = dict(status=status, started_utc=started.isoformat(),
                   notebook_seconds=round(notebook_seconds if notebook_seconds is not None else elapsed, 2),
                   elapsed_through_export_seconds=round(elapsed, 2), base_commit=base,
                   branch=branch, repository=PUSH_URL, notebook=source.name, python=platform.python_version(),
                   failed_stage=stage if error else None, error=error)
    (output / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{status}: {summary['notebook_seconds'] / 60:.2f} notebook minutes", flush=True)
    if not args.no_push:
        try:
            publish(root, output, branch, base, status)
        except subprocess.CalledProcessError as exc:
            print(f"Git publication failed: {exc}", file=sys.stderr)
            print(f"Results are preserved at {output}", file=sys.stderr)
            return 1
    return int(status != "completed")


if __name__ == "__main__":
    sys.exit(main())
