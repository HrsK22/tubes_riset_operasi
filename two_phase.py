import streamlit as st
import numpy as np
import pandas as pd

EPS = 1e-9
DISPLAY_DECIMALS = 6


# =========================
# Helpers
# =========================
def fmt(x: float) -> float:
    # for display rounding only
    if x is None:
        return x
    if abs(x) < EPS:
        return 0.0
    return float(np.round(x, DISPLAY_DECIMALS))


def sign_flip(s: str) -> str:
    # flip inequality when multiply by -1
    return {"<=": ">=", ">=": "<=", "=": "="}[s]


def build_standard_form(c, A, signs, b, sense):
    """
    Convert LP to standard form equality with slack/surplus/artificial.
    Returns:
      var_names: list of all variable names in order
      Aeq: (m, n_total) equality matrix
      beq: (m,)
      basis: list length m, basis var name for each row
      phase1_artificial: set of artificial var names
      c_phase2: objective coefficients aligned to var_names for MAX form (so tableau uses -c)
      eq_text: list of strings equations
    """
    m, n = A.shape

    # Convert MIN to MAX by negating objective (LK4 rule)
    if sense == "min":
        c_eff = -np.array(c, dtype=float)
    else:
        c_eff = np.array(c, dtype=float)

    # Start with decision variables
    var_names = [f"X{i+1}" for i in range(n)]
    A_work = np.array(A, dtype=float).copy()
    b_work = np.array(b, dtype=float).copy()
    signs_work = list(signs)

    # Normalize RHS to be non-negative
    for i in range(m):
        if b_work[i] < -EPS:
            A_work[i, :] *= -1
            b_work[i] *= -1
            signs_work[i] = sign_flip(signs_work[i])

    # We will append columns progressively
    cols = [A_work]  # list of (m, k) blocks
    basis = [None] * m
    artificial = []

    slack_count = 0
    surplus_count = 0
    art_count = 0

    # Build per constraint
    for i in range(m):
        s = signs_work[i]

        if s == "<=":
            # + slack
            slack_count += 1
            name = f"S{slack_count}"
            var_names.append(name)

            col = np.zeros((m, 1))
            col[i, 0] = 1.0
            cols.append(col)

            basis[i] = name

        elif s == ">=":
            # - surplus + artificial
            surplus_count += 1
            u_name = f"U{surplus_count}"  # surplus variable
            var_names.append(u_name)

            ucol = np.zeros((m, 1))
            ucol[i, 0] = -1.0
            cols.append(ucol)

            art_count += 1
            a_name = f"A{art_count}"
            var_names.append(a_name)

            acol = np.zeros((m, 1))
            acol[i, 0] = 1.0
            cols.append(acol)

            basis[i] = a_name
            artificial.append(a_name)

        elif s == "=":
            # + artificial
            art_count += 1
            a_name = f"A{art_count}"
            var_names.append(a_name)

            acol = np.zeros((m, 1))
            acol[i, 0] = 1.0
            cols.append(acol)

            basis[i] = a_name
            artificial.append(a_name)

        else:
            raise ValueError(f"Unknown sign: {s}")

    Aeq = np.concatenate(cols, axis=1)
    beq = b_work

    # Phase 2 objective coefficients aligned with var_names (MAX form)
    c_phase2 = np.zeros(len(var_names), dtype=float)
    # only decision vars have coefficients; slack/surplus/artificial are 0
    c_phase2[:n] = c_eff

    # Text equations
    eq_text = []
    for i in range(m):
        parts = []
        # decision vars
        for j in range(n):
            coef = A_work[i, j]
            if abs(coef) > EPS:
                parts.append(f"{coef:g}{var_names[j]}")
        # added vars in columns after n
        for j in range(n, len(var_names)):
            coef = Aeq[i, j]
            if abs(coef) > EPS:
                parts.append(f"{coef:g}{var_names[j]}")
        lhs = " + ".join(parts) if parts else "0"
        eq_text.append(f"{lhs} = {beq[i]:g}")

    return var_names, Aeq, beq, basis, set(artificial), c_phase2, eq_text, c_eff


def make_tableau(var_names, Aeq, beq, basis, obj_coeffs_tableau):
    """
    Create tableau with columns: [Z] + var_names + [RHS]
    Objective row format: -Z + sum(obj_coeffs_tableau[j]*var_j) = RHS
    Where for normal MAX objective, obj_coeffs_tableau = -c (as in LK).
    """
    m, n_total = Aeq.shape

    # tableau shape: (m+1) rows, (1 + n_total + 1) cols
    T = np.zeros((m + 1, 1 + n_total + 1), dtype=float)

    # Constraint rows
    # Z column = 0
    T[1:, 1:1 + n_total] = Aeq
    T[1:, -1] = beq

    # Objective row
    T[0, 0] = -1.0  # Z column
    T[0, 1:1 + n_total] = obj_coeffs_tableau
    T[0, -1] = 0.0

    return T


def canonicalize_objective(T, var_names, basis):
    """
    Make objective row consistent with current basis: coefficient of each basic variable in Z-row becomes 0.
    We do: Zrow <- Zrow - (coef_basic_in_Zrow) * (row_of_basic)
    """
    col_index = {name: idx for idx, name in enumerate(
        var_names)}  # idx in var_names
    for i, bname in enumerate(basis, start=1):
        if bname not in col_index:
            continue
        # tableau column index (offset by 1 because of Z col)
        j = 1 + col_index[bname]
        coef = T[0, j]
        if abs(coef) > EPS:
            T[0, :] = T[0, :] - coef * T[i, :]
    # clean tiny floats
    T[np.abs(T) < EPS] = 0.0
    return T


def select_entering(T):
    """
    Select entering variable column index (tableau index).
    Rule (LK MAX style): pick MOST NEGATIVE coefficient in Z-row among variable columns (exclude Z col and RHS).
    Return None if optimal.
    """
    row = T[0, 1:-1]
    min_val = np.min(row)
    if min_val >= -EPS:
        return None
    # argmin -> most negative
    j_rel = int(np.argmin(row))
    return 1 + j_rel


def ratio_test(T, enter_col):
    """
    Ratio test: min RHS / a_i_enter for rows where a_i_enter > 0
    Return leaving_row index in tableau (>=1), and ratios list (len m+1 with None for invalid/obj row)
    """
    m = T.shape[0] - 1
    ratios = [None] * (m + 1)  # include obj row placeholder at 0
    best = None
    best_row = None

    for i in range(1, m + 1):
        a = T[i, enter_col]
        if a > EPS:
            r = T[i, -1] / a
            ratios[i] = r
            if r >= -EPS and (best is None or r < best - EPS):
                best = r
                best_row = i
        else:
            ratios[i] = None

    return best_row, ratios


def pivot(T, basis, var_names, leave_row, enter_col):
    """
    Perform pivoting and update basis.
    """
    m, _ = T.shape
    pivot_val = T[leave_row, enter_col]
    if abs(pivot_val) < EPS:
        raise ValueError("Pivot too small / zero")

    # normalize pivot row
    T[leave_row, :] = T[leave_row, :] / pivot_val

    # eliminate column in other rows
    for i in range(m):
        if i == leave_row:
            continue
        factor = T[i, enter_col]
        if abs(factor) > EPS:
            T[i, :] = T[i, :] - factor * T[leave_row, :]

    # update basis name
    # because var columns start at 1; var_names aligns to those
    enter_name = var_names[enter_col - 1]
    basis[leave_row - 1] = enter_name

    # clean tiny
    T[np.abs(T) < EPS] = 0.0

    return T, basis


def current_solution(T, var_names, basis):
    """
    Return dict solution for all vars and Z value.
    Z value: from equation -Z + ... = RHS -> at BFS, Z = -RHS
    """
    sol = {name: 0.0 for name in var_names}
    for i, bname in enumerate(basis, start=1):
        sol[bname] = T[i, -1]
    z_val = -T[0, -1]
    return sol, z_val


def tableau_to_display_df(T, var_names, basis, enter_col=None, leave_row=None, ratios=None):
    """
    Build a display dataframe with columns: Basis | Z | vars... | RHS | Index
    """
    cols = ["Basis", "Z"] + var_names + ["RHS", "Index"]
    data = []

    # Objective row
    obj_row = ["Z", fmt(T[0, 0])] + [fmt(x)
                                     for x in T[0, 1:-1]] + [fmt(T[0, -1]), ""]
    data.append(obj_row)

    # Constraints
    for i, bname in enumerate(basis, start=1):
        idx_val = ""
        if ratios is not None and ratios[i] is not None:
            idx_val = fmt(ratios[i])
        row = [bname, fmt(T[i, 0])] + [fmt(x)
                                       for x in T[i, 1:-1]] + [fmt(T[i, -1]), idx_val]
        data.append(row)

    df = pd.DataFrame(data, columns=cols)

    # compute highlight maps (by label positions)
    enter_var = None
    if enter_col is not None:
        enter_var = var_names[enter_col - 1]  # column in df

    # styler
    def style_func(_df):
        styles = pd.DataFrame("", index=_df.index, columns=_df.columns)

        # highlight pivot column (entering variable) in red
        if enter_var is not None and enter_var in styles.columns:
            styles.loc[:, enter_var] = "background-color: #7a1f1f; color: white;"

        # highlight pivot row (leaving row) in red
        if leave_row is not None:
            # leave_row is tableau index; display df index aligns: 0=obj, 1=row1, 2=row2...
            disp_r = leave_row
            if disp_r < len(styles.index):
                styles.loc[disp_r,
                           :] = "background-color: #7a1f1f; color: white;"

        # (optional) emphasize pivot cell border
        if enter_var is not None and leave_row is not None:
            disp_r = leave_row
            if disp_r < len(styles.index) and enter_var in styles.columns:
                styles.loc[disp_r, enter_var] += "border: 2px solid #ffffff;"

        return styles

    styler = df.style.apply(style_func, axis=None)
    return df, styler


def two_phase_simplex(c, A, signs, b, sense, max_iter=50):
    """
    Full Two-Phase simplex returning logs for display.
    """
    var_names, Aeq, beq, basis, artificials, c_phase2, eq_text, c_eff = build_standard_form(
        c, A, signs, b, sense
    )

    # -------------------------
    # Phase 1: MAX(-w)
    # -------------------------
    # Objective coefficients in tableau row: for MAX objective use -c, so:
    # For Z = -w = -(sum A): coefficients c for A are (-1), others 0.
    # Tableau wants -c, so for A: -(-1)= +1? Wait:
    # LK style: objective row entries are -c (for MAX Z = c^T x).
    # Here MAX(-w): c_A = -1 => -c_A = +1 in row.
    # But we actually want entering rule based on negatives (improvement),
    # so we canonicalize: we’ll set row as:
    # -Z + ( +1*A ) = 0  then eliminate basic A’s by subtracting rows -> negatives appear on x columns.
    obj_phase1 = np.zeros(len(var_names), dtype=float)
    for k, name in enumerate(var_names):
        if name in artificials:
            obj_phase1[k] = 1.0  # -c for c=-1
        else:
            obj_phase1[k] = 0.0

    T1 = make_tableau(var_names, Aeq, beq, basis.copy(), obj_phase1)
    T1 = canonicalize_objective(T1, var_names, basis)

    phase1_logs = []

    for it in range(max_iter):
        enter_col = select_entering(T1)
        if enter_col is None:
            # optimal
            df, styler = tableau_to_display_df(
                T1, var_names, basis, None, None, None)
            sol, z_val = current_solution(T1, var_names, basis)
            phase1_logs.append({
                "iter": it,
                "enter": None,
                "leave": None,
                "pivot": None,
                "table_df": df,
                "table_styler": styler,
                "sol": sol,
                "z": z_val
            })
            break

        leave_row, ratios = ratio_test(T1, enter_col)
        if leave_row is None:
            df, styler = tableau_to_display_df(
                T1, var_names, basis, enter_col, None, ratios)
            phase1_logs.append({
                "iter": it,
                "enter": var_names[enter_col - 1],
                "leave": None,
                "pivot": None,
                "table_df": df,
                "table_styler": styler,
                "status": "Unbounded in Phase 1 (rare)",
            })
            return {
                "status": "unbounded_phase1",
                "var_names": var_names,
                "basis": basis,
                "eq_text": eq_text,
                "Aeq": Aeq,
                "beq": beq,
                "phase1_logs": phase1_logs,
            }

        pivot_val = T1[leave_row, enter_col]

        df, styler = tableau_to_display_df(
            T1, var_names, basis, enter_col, leave_row, ratios)
        sol, z_val = current_solution(T1, var_names, basis)
        phase1_logs.append({
            "iter": it,
            "enter": var_names[enter_col - 1],
            "leave": basis[leave_row - 1],
            "pivot": float(pivot_val),
            "table_df": df,
            "table_styler": styler,
            "sol": sol,
            "z": z_val
        })

        T1, basis = pivot(T1, basis, var_names, leave_row, enter_col)

    # Phase 1 feasibility check
    sol1, z1 = current_solution(T1, var_names, basis)
    # In Phase 1, Z is (-w). So w = -Z.
    w_val = -z1
    if w_val > 1e-6:
        return {
            "status": "infeasible",
            "w": w_val,
            "var_names": var_names,
            "basis": basis,
            "eq_text": eq_text,
            "Aeq": Aeq,
            "beq": beq,
            "phase1_logs": phase1_logs,
        }

    # -------------------------
    # Remove artificial columns (transition)
    # -------------------------
    keep_mask = [name not in artificials for name in var_names]
    keep_names = [n for n in var_names if n not in artificials]

    # If any artificial is still in basis, pivot it out if possible (value should be ~0)
    # Simple cleanup: try pivot with first non-artificial column with abs(coeff) > EPS
    col_map_old = {name: idx for idx, name in enumerate(var_names)}
    for i, bname in enumerate(basis, start=1):
        if bname in artificials:
            # try find entering among keep vars
            found = None
            for cname in keep_names:
                j_old = 1 + col_map_old[cname]
                if abs(T1[i, j_old]) > EPS:
                    found = j_old
                    break
            if found is not None:
                # pivot out
                leave_row = i
                enter_col = found
                T1, basis = pivot(T1, basis, var_names, leave_row, enter_col)

    # rebuild reduced tableau without artificial columns
    # Columns: Z + keep_vars + RHS
    keep_idx_old = [col_map_old[n] for n in keep_names]
    T1_reduced = np.zeros((T1.shape[0], 1 + len(keep_names) + 1), dtype=float)
    T1_reduced[:, 0] = T1[:, 0]
    for newj, oldj in enumerate(keep_idx_old, start=1):
        T1_reduced[:, newj] = T1[:, 1 + oldj]
    T1_reduced[:, -1] = T1[:, -1]

    # Also remove any basis names that were artificial but couldn't be pivoted out: drop redundant rows
    # If still artificial in basis, drop that row (it should be redundant with RHS ~0)
    rows_keep = [0]
    new_basis = []
    for i, bname in enumerate(basis, start=1):
        if bname in artificials:
            # drop row
            continue
        rows_keep.append(i)
        new_basis.append(bname)

    T2 = T1_reduced[rows_keep, :]
    basis2 = new_basis

    # Update var list after removal
    var2 = keep_names

    # -------------------------
    # Phase 2: original objective (MAX form) -> tableau row uses -c
    # -------------------------
    c2 = np.zeros(len(var2), dtype=float)
    # Fill decision vars only (X1..Xn)
    for i, name in enumerate(var2):
        if name.startswith("X"):
            idx = int(name[1:]) - 1
            if idx < len(c_eff):
                c2[i] = c_eff[idx]
    obj_phase2 = -c2  # LK style

    # Rebuild objective row into existing tableau structure
    # Reset objective row then canonicalize
    T2[0, :] = 0.0
    T2[0, 0] = -1.0
    T2[0, 1:1 + len(var2)] = obj_phase2
    T2[0, -1] = 0.0
    T2 = canonicalize_objective(T2, var2, basis2)

    phase2_logs = []

    for it in range(max_iter):
        enter_col = select_entering(T2)
        if enter_col is None:
            df, styler = tableau_to_display_df(
                T2, var2, basis2, None, None, None)
            sol, z_val = current_solution(T2, var2, basis2)
            phase2_logs.append({
                "iter": it,
                "enter": None,
                "leave": None,
                "pivot": None,
                "table_df": df,
                "table_styler": styler,
                "sol": sol,
                "z": z_val
            })
            break

        leave_row, ratios = ratio_test(T2, enter_col)
        if leave_row is None:
            df, styler = tableau_to_display_df(
                T2, var2, basis2, enter_col, None, ratios)
            phase2_logs.append({
                "iter": it,
                "enter": var2[enter_col - 1],
                "leave": None,
                "pivot": None,
                "table_df": df,
                "table_styler": styler,
                "status": "Unbounded in Phase 2",
            })
            return {
                "status": "unbounded",
                "var_names": var2,
                "basis": basis2,
                "eq_text": eq_text,
                "phase1_logs": phase1_logs,
                "phase2_logs": phase2_logs,
            }

        pivot_val = T2[leave_row, enter_col]
        df, styler = tableau_to_display_df(
            T2, var2, basis2, enter_col, leave_row, ratios)
        sol, z_val = current_solution(T2, var2, basis2)
        phase2_logs.append({
            "iter": it,
            "enter": var2[enter_col - 1],
            "leave": basis2[leave_row - 1],
            "pivot": float(pivot_val),
            "table_df": df,
            "table_styler": styler,
            "sol": sol,
            "z": z_val
        })

        T2, basis2 = pivot(T2, basis2, var2, leave_row, enter_col)

    sol_final, z_final = current_solution(T2, var2, basis2)

    # Extract only X variables for reporting
    x_vars = {k: v for k, v in sol_final.items() if k.startswith("X")}
    # If original was MIN, remember we flipped objective, so restore:
    if sense == "min":
        z_report = z_final
    else:
        z_report = -z_final

    return {
        "status": "optimal",
        "var_names": var2,
        "basis": basis2,
        "eq_text": eq_text,
        "phase1_logs": phase1_logs,
        "phase2_logs": phase2_logs,
        "x": x_vars,
        "z": z_report
    }


# =========================
# Streamlit UI
# =========================
st.set_page_config(page_title="Two-Phase Simplex (LK Style)", layout="wide")
st.title("Aplikasi LP — Two-Phase Simplex (Sesuai LK)")

with st.sidebar:
    st.subheader("Mode Input")
    st.write("✅ Default: Mode B (Input Terstruktur)")
    sense = st.selectbox("Tipe Masalah", ["max", "min"], index=0)
    n = st.slider("Jumlah Variabel (X)", 2, 5, 2)
    m = st.slider("Jumlah Kendala", 1, 6, 3)
    max_iter = st.slider("Maks Iterasi (per fase)", 10, 200, 50)

st.markdown("### 1) Fungsi Tujuan")
obj_cols = [f"X{i+1}" for i in range(n)]
obj = []
c1, c2 = st.columns([3, 2])
with c1:
    obj_inputs = st.columns(n)
    for i in range(n):
        with obj_inputs[i]:
            obj.append(st.number_input(
                f"Koef {obj_cols[i]}", value=0.0, step=1.0, key=f"c_{i}"))

st.markdown("### 2) Kendala (Grid)")
default_rows = []
for i in range(m):
    row = {f"X{j+1}": 0.0 for j in range(n)}
    row["Sign"] = "<="
    row["RHS"] = 0.0
    default_rows.append(row)

if "constraints_df" not in st.session_state or st.session_state.get("constraints_shape") != (m, n):
    st.session_state["constraints_df"] = pd.DataFrame(default_rows)
    st.session_state["constraints_shape"] = (m, n)

col_config = {
    f"X{j+1}": st.column_config.NumberColumn(format="%.6f") for j in range(n)}
col_config["Sign"] = st.column_config.SelectboxColumn(
    options=["<=", ">=", "="])
col_config["RHS"] = st.column_config.NumberColumn(format="%.6f")

constraints_df = st.data_editor(
    st.session_state["constraints_df"],
    use_container_width=True,
    num_rows="fixed",
    column_config=col_config
)

st.session_state["constraints_df"] = constraints_df.copy()

solve = st.button("Solve Two-Phase (LK Style)", type="primary")

if solve:
    try:
        A = constraints_df[[f"X{i+1}" for i in range(n)]].to_numpy(dtype=float)
        signs = constraints_df["Sign"].tolist()
        b = constraints_df["RHS"].to_numpy(dtype=float)

        result = two_phase_simplex(obj, A, signs, b, sense, max_iter=max_iter)

        st.divider()
        st.subheader("Standard Form (Persamaan)")
        st.write(
            "Konversi sesuai LK: ≤ tambah slack, ≥ kurang surplus + tambah artificial, = tambah artificial.")
        for eq in result.get("eq_text", []):
            st.write(eq)

        st.divider()
        st.subheader("Phase 1 — Iterasi (Z = -w)")
        st.caption(
            "Aturan pivot mengikuti LK (MAX): kolom kunci = koefisien paling negatif di baris Z, ratio test untuk baris kunci.")

        for log in result.get("phase1_logs", []):
            with st.expander(f"Phase 1 — Iterasi {log['iter']}"):
                st.dataframe(log["table_styler"], use_container_width=True)
                if log.get("enter") is not None:
                    st.write(
                        f"**Kolom kunci:** {log['enter']} | **Baris kunci:** {log['leave']} | **Pivot:** {fmt(log['pivot'])}")
                sol, zval = log.get("sol", {}), log.get("z", 0.0)
                st.write(
                    f"Nilai Z (=-w) saat ini: **{fmt(zval)}**  →  w = **{fmt(-zval)}**")

        if result["status"] == "infeasible":
            st.error(
                f"INFEASIBLE: Phase 1 menghasilkan w* = {fmt(result.get('w', 0.0))} > 0")
            st.stop()

        if result["status"] in ["unbounded_phase1"]:
            st.error("Unbounded di Phase 1 (jarang terjadi).")
            st.stop()

        st.divider()
        st.subheader("Phase 2 — Iterasi (Objective Asli)")
        for log in result.get("phase2_logs", []):
            with st.expander(f"Phase 2 — Iterasi {log['iter']}"):
                st.dataframe(log["table_styler"], use_container_width=True)
                if log.get("enter") is not None:
                    st.write(
                        f"**Kolom kunci:** {log['enter']} | **Baris kunci:** {log['leave']} | **Pivot:** {fmt(log['pivot'])}")
                sol, zval = log.get("sol", {}), log.get("z", 0.0)
                st.write(f"Nilai Z saat ini: **{fmt(zval)}**")

        if result["status"] == "unbounded":
            st.error("UNBOUNDED: solusi tidak terbatas pada Phase 2.")
            st.stop()

        st.divider()
        st.subheader("Solusi Optimal")
        x = result.get("x", {})
        z = result.get("z", 0.0)

        # tampilkan hanya X vars berurutan
        x_out = {k: fmt(v) for k, v in sorted(
            x.items(), key=lambda kv: int(kv[0][1:]))}
        st.json({"Solusi Optimal": x_out, "Nilai Z Optimal": fmt(z)})

    except Exception as e:
        st.error(f"Terjadi error: {e}")
        st.exception(e)
