"""
MAR Data Mining Decision Support Dashboard (Capstone Project 1)

SIMULATED DATA — FOR SYSTEM DEVELOPMENT AND TESTING ONLY. NOT ACTUAL COMPANY RECORDS.

Run locally:  streamlit run app.py
"""
import calendar
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             silhouette_score)
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LABEL = "SIMULATED DATA — FOR SYSTEM DEVELOPMENT AND TESTING ONLY. NOT ACTUAL COMPANY RECORDS."
DATA_PATH = Path(__file__).parent / "MAR_Simulated_Project_Records.csv"
CATS = ["Service_Type", "Customer_Type", "Barangay"]

st.set_page_config(page_title="MAR Decision Support Dashboard", page_icon="📊", layout="wide")


# =====================================================================
# DATA LOADING
# =====================================================================
@st.cache_data
def load_data(path):
    df = pd.read_csv(path, parse_dates=["Request_Date"])
    df["Request_Year"] = df["Request_Date"].dt.year
    df["Request_Month_Num"] = df["Request_Date"].dt.month
    df["Request_Month"] = df["Request_Date"].dt.to_period("M").dt.to_timestamp()
    df["Cost_Per_Sqm"] = df["Actual_Cost"] / df["Project_Size_Sqm"]
    df["Estimate_Error_Pct"] = (df["Actual_Cost"] / df["Estimated_Cost"] - 1) * 100
    return df


def peso(x):
    return "n/a" if pd.isna(x) else f"₱{x:,.0f}"


# =====================================================================
# ANALYTICS (pure functions)
# =====================================================================
def completed(f):
    return f[(f["Project_Status"] == "Completed") & f["Actual_Cost"].notna()]


def kpis(f):
    d = completed(f)
    total = d["Actual_Cost"].sum()
    return {
        "projects": len(f),
        "completed": len(d),
        "total_cost": total,
        "avg_cost": d["Actual_Cost"].mean() if len(d) else np.nan,
        "material_share": d["Material_Cost"].sum() / total if total else np.nan,
        "avg_days": d["Completion_Days"].mean() if len(d) else np.nan,
    }


def monthly_demand(f):
    idx = pd.date_range(f["Request_Month"].min(), f["Request_Month"].max(), freq="MS")
    m = f.groupby(["Request_Month", "Service_Type"]).size().unstack(fill_value=0)
    m = m.reindex(idx, fill_value=0)
    m.index.name = "Month"
    m["Total"] = m.sum(axis=1)
    return m


def demand_forecast(total, holdout=6, horizon=3):
    """Simple baselines: 3-month moving average vs overall mean, tested on the last months."""
    s = total.astype(float)
    if len(s) < holdout + 4:
        return None
    pos = range(len(s) - holdout, len(s))
    ma = [s.iloc[max(0, i - 3):i].mean() for i in pos]
    base = [s.iloc[:i].mean() for i in pos]
    actual = s.iloc[-holdout:].values
    out = {
        "mae_ma": mean_absolute_error(actual, ma),
        "rmse_ma": float(np.sqrt(mean_squared_error(actual, ma))),
        "mae_base": mean_absolute_error(actual, base),
        "holdout": pd.Series(ma, index=s.index[-holdout:]),
    }
    future = pd.date_range(s.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    out["forecast"] = pd.Series([s.iloc[-3:].mean()] * horizon, index=future)
    return out


def service_summary(f):
    d = completed(f)
    if d.empty:
        return pd.DataFrame()
    g = d.groupby("Service_Type")
    return g.agg(
        Projects=("Project_ID", "size"),
        Total_Actual_Cost=("Actual_Cost", "sum"),
        Median_Actual_Cost=("Actual_Cost", "median"),
        Median_Size_Sqm=("Project_Size_Sqm", "median"),
        Median_Cost_Per_Sqm=("Cost_Per_Sqm", "median"),
        Median_Days=("Completion_Days", "median"),
        Avg_Estimate_Error_Pct=("Estimate_Error_Pct", "mean"),
    ).round(1).reset_index()


# ---------- Regression ----------
def make_X(d):
    X = d[CATS + ["Project_Size_Sqm", "Request_Year"]].copy()
    X["Log_Size"] = np.log(X["Project_Size_Sqm"])
    return X


def build_models():
    def pre(num):
        return ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATS),
            ("num", "passthrough", num)])
    return {
        "Baseline (average cost)": Pipeline([
            ("pre", pre(["Project_Size_Sqm", "Request_Year"])), ("m", DummyRegressor())]),
        "Linear Regression (log-log)": Pipeline([
            ("pre", pre(["Log_Size", "Request_Year"])),
            ("m", TransformedTargetRegressor(regressor=LinearRegression(),
                                             func=np.log, inverse_func=np.exp))]),
        "Random Forest": Pipeline([
            ("pre", pre(["Project_Size_Sqm", "Request_Year"])),
            ("m", RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42))]),
    }


def base_feature(name):
    n = name.split("__", 1)[1]
    for k in CATS:
        if n.startswith(k):
            return k
    return n


@st.cache_resource
def train_models(df):
    d = completed(df).reset_index(drop=True)
    X, y = make_X(d), d["Actual_Cost"].astype(float).values
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    models = build_models()
    rows, cvpred = [], {}
    for name, mdl in models.items():
        p = cross_val_predict(mdl, X, y, cv=kf)
        cvpred[name] = p
        rows.append({"Model": name, "MAE (PHP)": mean_absolute_error(y, p),
                     "RMSE (PHP)": float(np.sqrt(mean_squared_error(y, p))),
                     "R²": r2_score(y, p)})
    metrics = pd.DataFrame(rows)
    cand = metrics[~metrics["Model"].str.startswith("Baseline")]
    best = cand.sort_values("MAE (PHP)").iloc[0]["Model"]
    ratio = y / np.clip(cvpred[best], 1, None)
    q10, q90 = np.quantile(ratio, [0.1, 0.9])
    fitted = build_models()[best].fit(X, y)
    rf = build_models()["Random Forest"].fit(X, y)
    names = rf.named_steps["pre"].get_feature_names_out()
    imp = (pd.Series(rf.named_steps["m"].feature_importances_,
                     index=[base_feature(n) for n in names])
           .groupby(level=0).sum().sort_values(ascending=False))
    pred = pd.DataFrame({"Project_ID": d["Project_ID"], "Service_Type": d["Service_Type"],
                         "Actual": y, "Predicted": cvpred[best]})
    return {"metrics": metrics, "best": best, "fitted": fitted, "q": (q10, q90),
            "importance": imp, "pred": pred, "n": len(d)}


def estimate_cost(bundle, service, customer, barangay, size, year):
    row = pd.DataFrame([{"Service_Type": service, "Customer_Type": customer,
                         "Barangay": barangay, "Project_Size_Sqm": float(size),
                         "Request_Year": int(year)}])
    est = float(bundle["fitted"].predict(make_X(row))[0])
    return est, est * bundle["q"][0], est * bundle["q"][1]


# ---------- Clustering ----------
def cluster_matrix(d):
    Z = pd.DataFrame({
        "size": np.log1p(d["Project_Size_Sqm"]),
        "cost": np.log1p(d["Actual_Cost"]),
        "days": d["Completion_Days"].astype(float),
        "cpsqm": np.log1p(d["Cost_Per_Sqm"]),
    })
    return StandardScaler().fit_transform(Z)


@st.cache_data
def elbow_table(d, kmax=8):
    X = cluster_matrix(d)
    rows = []
    for k in range(2, min(kmax, len(d) - 1) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        rows.append({"k": k, "Inertia": km.inertia_, "Silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)


@st.cache_data
def run_kmeans(d, k):
    X = cluster_matrix(d)
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    coords = PCA(n_components=2, random_state=42).fit_transform(X)
    out = d.copy()
    out["Cluster"] = ["Cluster " + str(c + 1) for c in km.labels_]
    out["PC1"], out["PC2"] = coords[:, 0], coords[:, 1]
    return out, silhouette_score(X, km.labels_)


def cluster_profile(c):
    g = c.groupby("Cluster")
    prof = g.agg(
        Projects=("Project_ID", "size"),
        Median_Size_Sqm=("Project_Size_Sqm", "median"),
        Median_Actual_Cost=("Actual_Cost", "median"),
        Median_Days=("Completion_Days", "median"),
        Median_Cost_Per_Sqm=("Cost_Per_Sqm", "median"),
        Main_Service=("Service_Type", lambda s: s.mode().iat[0]),
        Main_Customer=("Customer_Type", lambda s: s.mode().iat[0]),
    ).round(1).reset_index()
    return prof.sort_values("Median_Actual_Cost").reset_index(drop=True)


# ---------- Interpretation & recommendations ----------
def interpretation(f):
    d = completed(f)
    if f.empty:
        return ["No records match the current filters."]
    out = []
    vc = f["Service_Type"].value_counts()
    out.append(f"The most requested service in the filtered simulated data is {vc.index[0]} "
               f"({vc.iloc[0]} of {len(f)} requests, {vc.iloc[0] / len(f):.0%}).")
    if len(d):
        val = d.groupby("Service_Type")["Actual_Cost"].sum().sort_values(ascending=False)
        out.append(f"{val.index[0]} accounts for the largest share of completed project value "
                   f"({val.iloc[0] / val.sum():.0%}, {peso(val.iloc[0])}).")
        k = kpis(f)
        out.append(f"Materials make up about {k['material_share']:.0%} of actual cost; labor and other "
                   f"costs make up the rest.")
        cps = d.groupby("Service_Type")["Cost_Per_Sqm"].median().sort_values(ascending=False)
        out.append(f"Median cost per square meter is highest for {cps.index[0]} ({peso(cps.iloc[0])}) "
                   f"and lowest for {cps.index[-1]} ({peso(cps.iloc[-1])}).")
        err = d["Estimate_Error_Pct"].mean()
        word = "above" if err > 0 else "below"
        out.append(f"On average, actual cost is {abs(err):.1f}% {word} the estimated cost, which "
                   f"suggests quotations were {'too low' if err > 0 else 'slightly high'} on average.")
    mc = f.groupby("Request_Month_Num").size().sort_values(ascending=False)
    if len(f) >= 12:
        out.append(f"The busiest calendar months for requests are {calendar.month_name[mc.index[0]]} "
                   f"and {calendar.month_name[mc.index[1]]}.")
    yr = f.groupby("Request_Year").size()
    if len(yr) > 1:
        out.append("Requests per year: " + ", ".join(f"{y}: {n}" for y, n in yr.items()) +
                   " (the latest year may be incomplete if the date filter ends early).")
    return out


def recommendations(f):
    d = completed(f)
    recs = []
    if d.empty:
        return pd.DataFrame(columns=["Priority", "Area", "Recommendation", "Evidence"])
    for svc, g in f.groupby("Service_Type"):
        if len(g) < 8:
            continue
        mc = g.groupby("Request_Month_Num").size().sort_values(ascending=False)
        top = [calendar.month_abbr[m] for m in mc.index[:2]]
        recs.append(("Medium", "Stock and manpower",
                     f"Prepare materials and crew for {svc} ahead of its busiest request months ({', '.join(top)}).",
                     f"{int(mc.iloc[:2].sum())} of {len(g)} {svc} requests fall in {' and '.join(top)}."))
    err = d["Estimate_Error_Pct"].mean()
    if err > 2:
        recs.append(("High", "Quotation",
                     f"Add a contingency of about {round(err)}% to quotations, then re-check accuracy.",
                     f"Actual cost averages {err:.1f}% above the estimate across {len(d)} completed projects."))
    elif err < -2:
        recs.append(("Low", "Quotation", "Quotations are conservative; review whether prices are competitive.",
                     f"Actual cost averages {abs(err):.1f}% below the estimate."))
    else:
        recs.append(("Low", "Quotation", "Quotation accuracy is acceptable; keep monitoring.",
                     f"Average estimate error is {err:.1f}%."))
    by_svc = d.groupby("Service_Type")["Estimate_Error_Pct"].mean().sort_values(ascending=False)
    if by_svc.iloc[0] > 5:
        recs.append(("High", "Quotation", f"Review the quotation method for {by_svc.index[0]}.",
                     f"Its actual cost averages {by_svc.iloc[0]:.1f}% above the estimate."))
    over = int((d["Estimate_Error_Pct"] > 15).sum())
    if over:
        recs.append(("Medium", "Cost control", "Review projects whose actual cost exceeded the estimate by more than 15%.",
                     f"{over} of {len(d)} completed projects ({over / len(d):.0%}) exceeded the estimate by over 15%."))
    notpaid = d[d["Payment_Status"] != "Paid"]
    share = len(notpaid) / len(d)
    pr = "High" if share > 0.10 else "Medium" if share > 0.03 else "Low"
    recs.append((pr, "Collections", "Follow up on completed projects that are not fully paid.",
                 f"{len(notpaid)} of {len(d)} completed projects ({share:.0%}) are unpaid or partially paid, "
                 f"worth {peso(notpaid['Actual_Cost'].sum())} in actual cost."))
    val = d.groupby("Service_Type")["Actual_Cost"].sum().sort_values(ascending=False)
    recs.append(("Medium", "Service focus", f"Keep {val.index[0]} as a priority service and prepare standard material lists for it.",
                 f"It accounts for {val.iloc[0] / val.sum():.0%} of completed project value."))
    days = d.groupby("Service_Type")["Completion_Days"].median().sort_values(ascending=False)
    recs.append(("Low", "Scheduling", f"Block crew time in advance for {days.index[0]} jobs.",
                 f"Median completion time is {days.iloc[0]:.0f} days, the longest of all services."))
    lead = d.groupby("Lead_Source")["Actual_Cost"].sum().sort_values(ascending=False)
    recs.append(("Low", "Marketing", f"Keep investing in {lead.index[0]} as a lead source.",
                 f"It brought {lead.iloc[0] / lead.sum():.0%} of completed project value."))
    out = pd.DataFrame(recs, columns=["Priority", "Area", "Recommendation", "Evidence"])
    order = {"High": 0, "Medium": 1, "Low": 2}
    return out.sort_values("Priority", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)


# ---------- Report exports ----------
def build_excel(f, models=None):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame({"Notice": [LABEL]}).to_excel(xw, sheet_name="READ_ME", index=False)
        f.drop(columns=["Request_Month_Num", "Request_Month"], errors="ignore").to_excel(xw, sheet_name="Filtered_Data", index=False)
        ss = service_summary(f)
        if not ss.empty:
            ss.to_excel(xw, sheet_name="Service_Summary", index=False)
        monthly_demand(f).reset_index().to_excel(xw, sheet_name="Monthly_Demand", index=False)
        recommendations(f).to_excel(xw, sheet_name="Recommendations", index=False)
        if models is not None:
            models["metrics"].to_excel(xw, sheet_name="Model_Metrics", index=False)
    return buf.getvalue()


def build_html(f):
    k = kpis(f)
    ss = service_summary(f)
    items = "".join(f"<li>{t}</li>" for t in interpretation(f))
    kp = pd.DataFrame({"Indicator": ["Projects (filtered)", "Completed", "Total actual cost", "Average actual cost",
                                     "Material share of cost", "Average completion days"],
                       "Value": [k["projects"], k["completed"], peso(k["total_cost"]), peso(k["avg_cost"]),
                                 "n/a" if pd.isna(k["material_share"]) else f"{k['material_share']:.0%}",
                                 "n/a" if pd.isna(k["avg_days"]) else f"{k['avg_days']:.1f}"]})
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>MAR Decision Support Report</title>
<style>body{{font-family:Arial,sans-serif;margin:32px;color:#222}}h1,h2{{color:#1F4E78}}
.banner{{border:2px solid #C00000;background:#FDECEA;color:#C00000;font-weight:bold;padding:10px;text-align:center}}
table{{border-collapse:collapse;margin:8px 0}}th,td{{border:1px solid #bbb;padding:4px 8px;font-size:13px}}th{{background:#1F4E78;color:#fff}}</style></head><body>
<div class="banner">{LABEL}</div>
<h1>MAR Installation &amp; Fabrication Services: Decision Support Summary</h1>
<p>Filtered view generated by the dashboard. Open in a browser and print to PDF to save.</p>
<h2>Key indicators</h2>{kp.to_html(index=False, border=0)}
<h2>Service summary (completed projects)</h2>{ss.to_html(index=False, border=0) if not ss.empty else "<p>No completed projects.</p>"}
<h2>Interpretation</h2><ul>{items}</ul>
<h2>Recommended actions</h2>{recommendations(f).to_html(index=False, border=0)}
<div class="banner" style="margin-top:20px">{LABEL}</div></body></html>"""


# ===== UI =====
def banner():
    st.error(LABEL, icon="⚠️")


def show(fig, key):
    st.plotly_chart(fig, key=key)


def sidebar_filters(df):
    st.sidebar.header("Filters")
    dmin, dmax = df["Request_Date"].min().date(), df["Request_Date"].max().date()
    rng = st.sidebar.date_input("Request date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
    start, end = (rng[0], rng[1]) if isinstance(rng, (list, tuple)) and len(rng) == 2 else (dmin, dmax)
    svc = st.sidebar.multiselect("Service type", sorted(df["Service_Type"].unique()), default=sorted(df["Service_Type"].unique()))
    cust = st.sidebar.multiselect("Customer type", sorted(df["Customer_Type"].unique()), default=sorted(df["Customer_Type"].unique()))
    brg = st.sidebar.multiselect("Barangay (blank = all)", sorted(df["Barangay"].unique()))
    stat = st.sidebar.multiselect("Project status", sorted(df["Project_Status"].unique()), default=sorted(df["Project_Status"].unique()))
    f = df[(df["Request_Date"].dt.date >= start) & (df["Request_Date"].dt.date <= end)
           & df["Service_Type"].isin(svc) & df["Customer_Type"].isin(cust) & df["Project_Status"].isin(stat)]
    if brg:
        f = f[f["Barangay"].isin(brg)]
    return f


def page_explore(f):
    st.header("1. Data Exploration")
    k = kpis(f)
    c = st.columns(5)
    c[0].metric("Projects", f"{k['projects']:,}")
    c[1].metric("Completed", f"{k['completed']:,}")
    c[2].metric("Total actual cost", peso(k["total_cost"]))
    c[3].metric("Average actual cost", peso(k["avg_cost"]))
    c[4].metric("Material share of cost", "n/a" if pd.isna(k["material_share"]) else f"{k['material_share']:.0%}")
    d = completed(f)
    a, b = st.columns(2)
    with a:
        counts = f["Service_Type"].value_counts().reset_index()
        counts.columns = ["Service_Type", "Projects"]
        show(px.bar(counts, x="Projects", y="Service_Type", orientation="h", title="Projects per service type"), "ex_svc")
    with b:
        if len(d):
            show(px.histogram(d, x="Actual_Cost", nbins=25, title="Distribution of actual cost (PHP)"), "ex_cost")
    a, b = st.columns(2)
    with a:
        show(px.histogram(f, x="Project_Size_Sqm", nbins=25, title="Distribution of project size (sqm)"), "ex_size")
    with b:
        miss = f.isna().sum().rename("Missing values").reset_index()
        miss.columns = ["Column", "Missing values"]
        miss = miss[miss["Missing values"] > 0]
        st.subheader("Missing values")
        st.caption("Blank costs and durations belong to Ongoing or Cancelled projects.")
        st.dataframe(miss, hide_index=True)
    st.subheader("Dataset overview")
    cols = ["Project_ID", "Request_Date", "Service_Type", "Customer_Type", "Barangay", "Project_Size_Sqm",
            "Estimated_Cost", "Actual_Cost", "Project_Status", "Completion_Days", "Payment_Status", "Lead_Source"]
    st.dataframe(f[cols], hide_index=True)
    st.subheader("Summary statistics (completed projects)")
    if len(d):
        st.dataframe(d[["Project_Size_Sqm", "Material_Cost", "Labor_Cost", "Other_Cost", "Actual_Cost", "Completion_Days"]].describe().round(1))


def page_mining(f, df):
    st.header("2. Data Mining Analysis")
    t1, t2, t3 = st.tabs(["Regression: project cost", "Clustering: project groups", "Demand over time"])
    with t1:
        bundle = train_models(df)
        st.caption(f"Models are trained on all {bundle['n']} completed simulated projects (not only the filtered view) "
                   f"and evaluated with 5-fold cross-validation. Best model by MAE: **{bundle['best']}**.")
        m = bundle["metrics"].copy()
        st.dataframe(m.style.format({"MAE (PHP)": "{:,.0f}", "RMSE (PHP)": "{:,.0f}", "R²": "{:.3f}"}), hide_index=True)
        a, b = st.columns(2)
        with a:
            p = bundle["pred"]
            fig = px.scatter(p, x="Actual", y="Predicted", color="Service_Type", hover_data=["Project_ID"],
                             title="Actual vs predicted cost (cross-validated)")
            mx = float(max(p["Actual"].max(), p["Predicted"].max()))
            fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", name="Perfect prediction",
                                     line=dict(dash="dash", color="gray")))
            show(fig, "reg_scatter")
        with b:
            imp = bundle["importance"].reset_index()
            imp.columns = ["Feature", "Importance"]
            show(px.bar(imp, x="Importance", y="Feature", orientation="h", title="Feature importance (Random Forest)"), "reg_imp")
        st.info("Simulated costs follow clean size-based rules, so scores here are likely higher than on real records.")
    with t2:
        d = completed(f)
        if len(d) < 12:
            st.warning("At least 12 completed projects are needed for clustering. Widen the filters.")
        else:
            el = elbow_table(d)
            k = st.slider("Number of clusters (k)", 2, int(el["k"].max()), min(3, int(el["k"].max())))
            a, b = st.columns(2)
            with a:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=el["k"], y=el["Inertia"], mode="lines+markers", name="Inertia (elbow)"))
                fig.update_layout(title="Elbow method", xaxis_title="k", yaxis_title="Inertia")
                show(fig, "el_inertia")
            with b:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=el["k"], y=el["Silhouette"], mode="lines+markers", name="Silhouette"))
                fig.update_layout(title="Silhouette score", xaxis_title="k", yaxis_title="Silhouette")
                show(fig, "el_sil")
            c, sil = run_kmeans(d, k)
            st.metric("Silhouette score for chosen k", f"{sil:.3f}")
            show(px.scatter(c, x="PC1", y="PC2", color="Cluster", symbol="Service_Type",
                            hover_data=["Project_ID", "Actual_Cost", "Project_Size_Sqm"],
                            title="Project clusters (2D PCA projection)"), "cl_scatter")
            st.subheader("Cluster profiles")
            st.dataframe(cluster_profile(c), hide_index=True)
    with t3:
        mdl = monthly_demand(f)
        total = mdl["Total"]
        fig = px.line(mdl.drop(columns="Total").reset_index().melt("Month", var_name="Service", value_name="Requests"),
                      x="Month", y="Requests", color="Service", title="Monthly requests by service")
        show(fig, "dem_line")
        fc = demand_forecast(total)
        if fc is None:
            st.info("Not enough months in the filtered data for the baseline forecast.")
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=total.index, y=total.values, mode="lines+markers", name="Actual requests"))
            fig.add_trace(go.Scatter(x=fc["holdout"].index, y=fc["holdout"].values, mode="lines", name="3-month moving average (hold-out)"))
            fig.add_trace(go.Scatter(x=fc["forecast"].index, y=fc["forecast"].values, mode="lines+markers",
                                     name="Baseline forecast", line=dict(dash="dash")))
            fig.update_layout(title="Total monthly requests and baseline forecast")
            show(fig, "dem_fc")
            c = st.columns(3)
            c[0].metric("Hold-out MAE (moving average)", f"{fc['mae_ma']:.2f}")
            c[1].metric("Hold-out RMSE (moving average)", f"{fc['rmse_ma']:.2f}")
            c[2].metric("Hold-out MAE (overall mean)", f"{fc['mae_base']:.2f}")
            st.caption("This is a simple baseline forecast on simulated data. Request counts per month are small, "
                       "so use it to test the dashboard, not to plan the real business.")


def page_visual(f):
    st.header("3. Interactive Visualization")
    d = completed(f)
    t = st.tabs(["Cost by service", "Cost composition", "Size vs cost", "Location", "Customers and leads", "Seasonality and yearly demand"])
    with t[0]:
        if len(d):
            show(px.box(d, x="Service_Type", y="Actual_Cost", points="all", hover_data=["Project_ID"], title="Actual cost by service type"), "v_box")
    with t[1]:
        if len(d):
            comp = d.groupby("Service_Type")[["Material_Cost", "Labor_Cost", "Other_Cost"]].mean().reset_index()
            show(px.bar(comp.melt("Service_Type"), x="Service_Type", y="value", color="variable", barmode="stack",
                        labels={"value": "Average cost (PHP)", "variable": "Cost type"}, title="Average cost composition"), "v_comp")
    with t[2]:
        if len(d):
            show(px.scatter(d, x="Project_Size_Sqm", y="Actual_Cost", color="Service_Type", hover_data=["Project_ID", "Barangay"],
                            title="Project size vs actual cost"), "v_scatter")
    with t[3]:
        g = f.groupby("Barangay").agg(Projects=("Project_ID", "size"), Median_Cost=("Actual_Cost", "median")).reset_index().sort_values("Projects", ascending=False)
        show(px.bar(g, x="Barangay", y="Projects", hover_data=["Median_Cost"], title="Projects per barangay"), "v_brgy")
    with t[4]:
        a, b = st.columns(2)
        with a:
            g = f.groupby(["Customer_Type", "Service_Type"]).size().reset_index(name="Projects")
            show(px.bar(g, x="Customer_Type", y="Projects", color="Service_Type", title="Customer type by service"), "v_cust")
        with b:
            g = f.groupby(["Lead_Source", "Payment_Status"]).size().reset_index(name="Projects")
            show(px.bar(g, x="Lead_Source", y="Projects", color="Payment_Status", title="Lead source and payment status"), "v_lead")
    with t[5]:
        a, b = st.columns(2)
        with a:
            pv = f.pivot_table(index="Service_Type", columns="Request_Month_Num", values="Project_ID", aggfunc="count", fill_value=0)
            pv = pv.reindex(columns=range(1, 13), fill_value=0)
            pv.columns = [calendar.month_abbr[m] for m in pv.columns]
            show(px.imshow(pv, aspect="auto", labels=dict(color="Requests"), title="Requests by calendar month"), "v_heat")
        with b:
            g = f.groupby(["Request_Year", "Service_Type"]).size().reset_index(name="Requests")
            show(px.bar(g, x="Request_Year", y="Requests", color="Service_Type", title="Yearly demand"), "v_year")
    st.subheader("Drill down")
    svc = st.selectbox("Choose a service to list its projects", ["(all)"] + sorted(f["Service_Type"].unique()))
    sub = f if svc == "(all)" else f[f["Service_Type"] == svc]
    st.dataframe(sub.drop(columns=["Request_Month_Num", "Request_Month", "Data_Label"], errors="ignore"), hide_index=True)


def page_interpret(f):
    st.header("4. Interpretation and Insights")
    st.caption("Plain-language reading of the filtered simulated data. These describe the simulated file only.")
    for t in interpretation(f):
        st.markdown("- " + t)
    d = completed(f)
    if len(d):
        st.subheader("Service summary (completed projects)")
        st.dataframe(service_summary(f), hide_index=True)


def page_decision(f, df):
    st.header("5. Decision Support")
    st.subheader("Project cost estimator")
    bundle = train_models(df)
    a, b, c = st.columns(3)
    svc = a.selectbox("Service type", sorted(df["Service_Type"].unique()))
    cust = b.selectbox("Customer type", sorted(df["Customer_Type"].unique()))
    brg = c.selectbox("Barangay", sorted(df["Barangay"].unique()))
    sub = df[df["Service_Type"] == svc]
    lo, hi = float(sub["Project_Size_Sqm"].min()), float(sub["Project_Size_Sqm"].max())
    a, b = st.columns(2)
    size = a.number_input("Project size (sqm)", min_value=1.0, max_value=float(hi * 1.5), value=float(round(sub["Project_Size_Sqm"].median(), 1)), step=1.0)
    year = b.selectbox("Year", sorted(df["Request_Year"].unique()), index=len(df["Request_Year"].unique()) - 1)
    est, low, high = estimate_cost(bundle, svc, cust, brg, size, year)
    c = st.columns(3)
    c[0].metric("Estimated cost", peso(est))
    c[1].metric("Likely range (low)", peso(low))
    c[2].metric("Likely range (high)", peso(high))
    st.caption(f"Model: {bundle['best']}. The range covers the middle 80% of cross-validated errors on simulated data. "
               f"Training sizes for {svc} run from {lo:,.1f} to {hi:,.1f} sqm; estimates outside that range are unreliable.")
    st.subheader("Recommended actions")
    recs = recommendations(f)
    st.dataframe(recs, hide_index=True)
    st.subheader("Projects that exceeded their estimate by more than 15%")
    d = completed(f)
    flag = d[d["Estimate_Error_Pct"] > 15][["Project_ID", "Service_Type", "Estimated_Cost", "Actual_Cost", "Estimate_Error_Pct"]]
    st.dataframe(flag.round(1), hide_index=True)


def page_report(f, df):
    st.header("6. Reporting")
    st.caption("Downloads reflect the current sidebar filters. Every file carries the simulation notice.")
    st.download_button("Download filtered data (CSV)", f.drop(columns=["Request_Month_Num", "Request_Month"], errors="ignore").to_csv(index=False).encode("utf-8-sig"),
                       "MAR_filtered_data.csv", "text/csv")
    st.download_button("Download summary workbook (Excel)", build_excel(f, train_models(df)), "MAR_summary.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.download_button("Download printable report (HTML, print to PDF)", build_html(f).encode("utf-8"),
                       "MAR_report.html", "text/html")
    st.subheader("Report preview")
    for t in interpretation(f):
        st.markdown("- " + t)


def main():
    if not DATA_PATH.exists():
        st.error(f"Data file not found: {DATA_PATH.name}. Keep it in the same folder as app.py.")
        st.stop()
    df = load_data(DATA_PATH)
    st.title("MAR Installation & Fabrication Services: Decision Support Dashboard")
    banner()
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Module", ["1. Data Exploration", "2. Data Mining Analysis", "3. Interactive Visualization",
                                       "4. Interpretation", "5. Decision Support", "6. Reporting"])
    f = sidebar_filters(df)
    st.sidebar.caption(f"{len(f)} of {len(df)} records selected")
    if f.empty:
        st.warning("No records match the current filters.")
        st.stop()
    if page.startswith("1"):
        page_explore(f)
    elif page.startswith("2"):
        page_mining(f, df)
    elif page.startswith("3"):
        page_visual(f)
    elif page.startswith("4"):
        page_interpret(f)
    elif page.startswith("5"):
        page_decision(f, df)
    else:
        page_report(f, df)
    st.divider()
    st.caption(LABEL)


main()
