from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from flask import Flask, render_template, request
import numpy as np

# ============================================================
# Load solver from two_phase.py WITHOUT running Streamlit UI section
# ============================================================


def _load_two_phase_solver(path: str = "two_phase.py") -> Any:
    # two_phase.py contains Streamlit UI at top-level, so importing directly will execute UI code.
    # We load only the solver part by executing the file up to the Streamlit UI marker.
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    marker = "# =========================\n# Streamlit UI"
    if marker in src:
        src = src.split(marker, 1)[0]
    ns: Dict[str, Any] = {}
    exec(compile(src, path, "exec"), ns, ns)
    if "two_phase_simplex" not in ns:
        raise RuntimeError(
            "two_phase_simplex not found in two_phase.py (solver section).")
    return ns["two_phase_simplex"]


two_phase_simplex = _load_two_phase_solver("two_phase.py")

app = Flask(__name__, template_folder="templates")

# -----------------------------
# Helpers
# -----------------------------


def _to_float_list(values: List[str]) -> List[float]:
    out: List[float] = []
    for v in values:
        v = (v or "").strip()
        out.append(float(v) if v != "" else 0.0)
    return out


def _parse_A_from_form(m: int, n: int) -> List[List[float]]:
    A: List[List[float]] = []
    for i in range(m):
        row: List[float] = []
        for j in range(n):
            key = f"A[{i}][{j}]"
            val = request.form.get(key, "").strip()
            row.append(float(val) if val != "" else 0.0)
        A.append(row)
    return A


def _rename_label(token: Any, var_labels: List[str]) -> str:
    m = re.fullmatch(r"X(\d+)", str(token))
    if not m:
        return str(token)
    idx = int(m.group(1)) - 1
    if 0 <= idx < len(var_labels) and var_labels[idx].strip():
        return var_labels[idx].strip()
    return str(token)


def _rename_equation(eq: str, var_labels: List[str]) -> str:
    def repl(m):
        k = int(m.group(1)) - 1
        if 0 <= k < len(var_labels) and var_labels[k].strip():
            return var_labels[k].strip()
        return f"X{k+1}"
    return re.sub(r"X(\d+)", repl, eq)


def _df_to_records(df) -> Tuple[List[str], List[Dict[str, Any]]]:
    cols = list(df.columns)
    rows = df.to_dict(orient="records")
    return cols, rows

# -----------------------------
# Routes (layout mengikuti contoh teman)
# -----------------------------


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/two-phase")
def two_phase_page():
    return render_template("two_phase.html")


@app.route("/hitung", methods=["POST"])
def hitung():
    try:
        sense = (request.form.get("sense", "max") or "max").lower()
        var_labels = request.form.getlist("var_name[]")
        c = _to_float_list(request.form.getlist("c[]"))
        n = len(c)
        if len(var_labels) < n:
            var_labels = var_labels + \
                [f"X{i+1}" for i in range(len(var_labels), n)]
        if len(var_labels) > n:
            var_labels = var_labels[:n]

        b = _to_float_list(request.form.getlist("b[]"))
        signs = request.form.getlist("sign[]")
        m = len(b)
        if len(signs) != m:
            raise ValueError(
                "Jumlah tanda kendala tidak sama dengan jumlah kendala.")

        A = _parse_A_from_form(m, n)

        # two_phase.py expects numpy arrays (uses .shape). Keep two_phase.py untouched; convert here.
        c_np = np.array(c, dtype=float)
        A_np = np.array(A, dtype=float)
        b_np = np.array(b, dtype=float)

        res = two_phase_simplex(
            c=c_np, A=A_np, signs=signs, b=b_np, sense=sense, max_iter=50)
        status = res.get("status", "unknown")
        if status != "optimal":
            alasan = []
            if status == "infeasible":
                alasan.append("Model tidak feasible pada Phase 1 (w* > 0).")
            elif status == "unbounded":
                alasan.append(
                    "Model tidak memiliki batas (unbounded) pada Phase 2.")
            else:
                alasan.append("Solver mengembalikan status tidak dikenal.")
            return render_template("result.html", status=status, alasan=alasan, sense=sense, z=None, x_list=[], eq_text=[], phase1=[], phase2=[])

        x = res.get("x", {})
        x_list = []
        for i in range(n):
            key = f"X{i+1}"
            x_list.append({"key": key, "label": var_labels[i].strip(
            ) or key, "value": float(x.get(key, 0.0))})

        phase1 = []
        for log in res.get("phase1_logs", []):
            df = log.get("table_df")
            cols, rows = _df_to_records(df)
            cols_ren = [_rename_label(cn, var_labels) for cn in cols]
            rows_ren = []
            for r in rows:
                nr = {}
                for cn, cnr in zip(cols, cols_ren):
                    val = r.get(cn)
                    if cn == "Basis":
                        val = _rename_label(val, var_labels)
                    nr[cnr] = val
                rows_ren.append(nr)
            phase1.append({"iter": log.get("iter"), "enter": _rename_label(log.get("enter"), var_labels) if log.get("enter") else None, "leave": _rename_label(
                log.get("leave"), var_labels) if log.get("leave") else None, "pivot": log.get("pivot"), "z": log.get("z"), "columns": cols_ren, "rows": rows_ren})

        phase2 = []
        for log in res.get("phase2_logs", []):
            df = log.get("table_df")
            cols, rows = _df_to_records(df)
            cols_ren = [_rename_label(cn, var_labels) for cn in cols]
            rows_ren = []
            for r in rows:
                nr = {}
                for cn, cnr in zip(cols, cols_ren):
                    val = r.get(cn)
                    if cn == "Basis":
                        val = _rename_label(val, var_labels)
                    nr[cnr] = val
                rows_ren.append(nr)
            phase2.append({"iter": log.get("iter"), "enter": _rename_label(log.get("enter"), var_labels) if log.get("enter") else None, "leave": _rename_label(
                log.get("leave"), var_labels) if log.get("leave") else None, "pivot": log.get("pivot"), "z": log.get("z"), "columns": cols_ren, "rows": rows_ren})

        eq_text = [_rename_equation(eq, var_labels)
                   for eq in res.get("eq_text", [])]
        z = res.get("z")

        return render_template("result.html", status="optimal", alasan=[], sense=sense, z=z, x_list=x_list, eq_text=eq_text, phase1=phase1, phase2=phase2)

    except Exception as e:
        return render_template("result.html", status="error", alasan=[f"Error: {str(e)}"], sense=(request.form.get("sense", "max") or "max").lower(), z=None, x_list=[], eq_text=[], phase1=[], phase2=[])


if __name__ == "__main__":
    app.run(debug=True)
