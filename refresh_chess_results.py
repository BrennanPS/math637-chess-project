"""Refresh selected cells of the November 29 chess report from its project folder."""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

# Stable Jupyter cell IDs from executed.ipynb, in dependency order.
SELECTED = """
29c5be55
1dda613c 88254cd4 6a4d9a11 a098bb71 93200a95 34c54eb1
dc735c13 7977e034 ddf5cb6d a765e5b2 71524fef 6888817a
e2dbd8a5 e41d34c9 48c31777 8e46900f 37949ad3 d0fbb160 c888e61e 7626d578
""".split()


def prepare_cells(notebook):
    by_id = {cell.get("id"): cell for cell in notebook["cells"]}
    selected = [by_id[key] for key in SELECTED]
    for cell in selected:
        key = cell["id"]
        source = "".join(cell["source"])
        if key == "29c5be55" and '(RUN / "lr5k").mkdir' not in source:
            source += '\n(RUN / "lr5k").mkdir(exist_ok=True)\n'

        if key == "1dda613c" and not source.startswith("%%capture"):
            source = "%%capture\n" + source
        if key == "dc735c13":
            source = source.replace("    model_root=MODELS,", '    model_root=MODELS / "lr5k",')
            if "max_iter=" not in source:
                source = source.replace("        C=C,", "        C=C,\n        max_iter=5000,")
            if "max_iter=5000" not in source or 'MODELS / "lr5k"' not in source:
                sys.exit("Check the logistic grid call in section 3.1 before running.")
        # Give the updated logistic predictions a fresh cache. Deep predictions
        # still use the original RUN directory and the original checkpoint paths.
        if key in {"7977e034", "6888817a", "e2dbd8a5", "d0fbb160"}:
            import re
            source = re.sub(
                r"(me\.(?:saved_logistic_predictions|selected_logistic_scores)\([^)]*?)\bRUN\b(?! /)",
                r'\1RUN / "lr5k"', source,
            )
        cell["source"] = source.splitlines(keepends=True)
    return selected


def publish_results(project):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")
    branch = f"runs/logistic-5000-{stamp}"
    files = ["executed.ipynb", "logistic_regression.py", Path(__file__).name]
    subprocess.run(["git", "switch", "-c", branch], cwd=project, check=True)
    subprocess.run(["git", "add", "-f", "--", *files], cwd=project, check=True)
    subprocess.run(
        ["git", "commit", "--only", "-m", "Refresh logistic regression and BMF results", "--", *files],
        cwd=project, check=True,
    )
    print(f"Pushing {branch}. If the push fails, retry with: git push -u origin {branch}", flush=True)
    subprocess.run(["git", "push", "-u", "origin", branch], cwd=project, check=True)
    print(f"Published origin/{branch}")


def main():
    path = Path("executed.ipynb").resolve()
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = prepare_cells(notebook)
    if "--check" in sys.argv:
        print(f"Matched {len(cells)} cells. Neither neural-network training cell is selected.")
        return
    subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=path.parent, check=True)
    subprocess.run(["git", "remote", "get-url", "origin"], cwd=path.parent, check=True, stdout=subprocess.DEVNULL)
    start = perf_counter()
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder)
        kernel = temp / "kernels" / "chess-refresh"
        kernel.mkdir(parents=True)
        spec = {"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "Chess project", "language": "python"}
        (kernel / "kernel.json").write_text(json.dumps(spec), encoding="utf-8")
        # nbconvert runs in the input notebook's folder. Switch to project root
        # before evaluating the report's relative paths.
        bootstrap = {
            "cell_type": "code", "id": "refresh-setup", "metadata": {},
            "execution_count": None, "outputs": [],
            "source": f"import os\nos.chdir({str(path.parent)!r})\nimport sys\nsys.path.insert(0, os.getcwd())",
        }
        partial = dict(notebook, cells=[bootstrap, *cells])
        check = dict(bootstrap, id="refresh-check", source=(
            'for table in ("initial.parquet", "heads.parquet"):\n'
            '    assert (RUN / table).is_file(), f"Missing saved screening table: {RUN / table}"'
        ))
        partial["cells"].insert(2, check)
        partial_path = temp / "selected.ipynb"
        partial_path.write_text(json.dumps(partial), encoding="utf-8")
        env = os.environ.copy()
        env["JUPYTER_PATH"] = str(temp) + os.pathsep + env.get("JUPYTER_PATH", "")
        subprocess.run([
            sys.executable, "-m", "nbconvert", "--execute", "--to", "notebook",
            "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=chess-refresh",
            "--output", "finished.ipynb", str(partial_path),
        ], cwd=path.parent, env=env, check=True)
        refreshed = json.loads((temp / "finished.ipynb").read_text(encoding="utf-8"))
        updates = {cell["id"]: cell for cell in refreshed["cells"] if cell["id"] in SELECTED}
        if set(updates) != set(SELECTED):
            sys.exit("Unexpected executed cells. Original notebook preserved.")
        notebook["cells"] = [updates.get(cell.get("id"), cell) for cell in notebook["cells"]]
        out = temp / "merged.ipynb"
        out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        out.replace(path)
    print(f"Updated {path.name} in {(perf_counter() - start) / 60:.1f} minutes.")

    publish_results(path.parent)


if __name__ == "__main__":
    main()
