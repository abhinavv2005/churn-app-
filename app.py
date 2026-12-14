"""
Telecom Customer Churn: Risk Scoring and Retention Targeting
QM389 Individual Project | Abhinav Karra

Run locally:   streamlit run app.py
Deploy:        Streamlit Community Cloud or Hugging Face Spaces (Streamlit SDK)
Data:          IBM Telco Customer Churn (Telco-Customer-Churn.csv, same folder)

The app trains its models on start-up (about 10-20 seconds, then cached) so the
deployed tool is fully reproducible from the dataset alone.
"""

import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------
# Page setup and style
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Churn Risk and Retention Targeting",
    page_icon="📉",
    layout="wide",
)

NAVY, RED, TEAL, GREY, LIGHT = "#1F3A5F", "#D1495B", "#2A9D8F", "#8A94A6", "#E8ECF2"

st.markdown(
    f"""
    <style>
      .block-container {{padding-top: 2rem; max-width: 1250px;}}
      h1, h2, h3 {{color: {NAVY};}}
      div[data-testid="stMetric"] {{
          background: #F6F8FB; border: 1px solid {LIGHT};
          padding: 12px 16px; border-radius: 10px;
      }}
      .takeaway {{
          background: #F6F8FB; border-left: 4px solid {NAVY};
          padding: 10px 16px; border-radius: 4px; margin: 6px 0 14px 0;
      }}
      .tier {{padding: 14px 18px; border-radius: 10px; color: white;
              font-size: 1.05rem; font-weight: 600;}}
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_FILE = "Telco-Customer-Churn.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
SEED = 42
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "AddOnCount", "AvgMonthlySpend"]
ADDONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def show(fig):
    """Render a plotly figure full width (works on old and new Streamlit)."""
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def takeaway(text):
    st.markdown(f'<div class="takeaway">{text}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Data preparation (the wrangling steps from the mid-term, plus the planned
# feature engineering)
# --------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(), errors="coerce"
    ).fillna(0.0)  # 11 blanks, all tenure = 0 (new customers, not yet billed)
    if df["SeniorCitizen"].dtype != object:
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["AddOnCount"] = (df[ADDONS] == "Yes").sum(axis=1)
    df["AvgMonthlySpend"] = np.where(
        df["tenure"] > 0, df["TotalCharges"] / df["tenure"].clip(lower=1), df["MonthlyCharges"]
    )
    return df


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    path = DATA_FILE if os.path.exists(DATA_FILE) else DATA_URL
    return clean(pd.read_csv(path))


def cramers_v(a: pd.Series, b: pd.Series):
    table = pd.crosstab(a, b)
    chi2, p, _, _ = chi2_contingency(table)
    n = table.to_numpy().sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return v, p


# --------------------------------------------------------------------------
# Modelling (stratified 75/25 hold-out, stratified 5-fold CV tuning)
# --------------------------------------------------------------------------
def make_preprocessor(cat_cols):
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )


@st.cache_resource(show_spinner="Training and tuning models (about 15 seconds, one time)...")
def train_models():
    raw = load_data()
    df = add_features(raw)
    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["customerID", "Churn"])
    cat_cols = [c for c in X.columns if c not in NUMERIC]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED
    )
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    specs = {
        "Logistic regression": (
            LogisticRegression(max_iter=3000, class_weight="balanced"),
            {"model__C": [0.01, 0.1, 1.0]},
        ),
        "Random forest": (
            RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=1),
            {
                "model__n_estimators": [200],
                "model__max_depth": [6, 10],
                "model__min_samples_leaf": [5, 20],
            },
        ),
        "Gradient boosting": (
            HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
            {
                "model__learning_rate": [0.05],
                "model__max_depth": [3],
                "model__max_iter": [150, 300],
            },
        ),
    }

    fitted, rows, test_scores = {}, [], {}
    for name, (est, grid) in specs.items():
        pipe = Pipeline([("prep", make_preprocessor(cat_cols)), ("model", est)])
        gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=1).fit(X_tr, y_tr)
        p = gs.predict_proba(X_te)[:, 1]
        pred = (p >= 0.5).astype(int)
        order = np.argsort(-p)
        top = y_te.to_numpy()[order][: len(p) // 10].mean()
        rows.append(
            {
                "Model": name,
                "CV AUC (train, 5-fold)": gs.best_score_,
                "Test AUC": roc_auc_score(y_te, p),
                "Churn recall": recall_score(y_te, pred),
                "Precision": precision_score(y_te, pred),
                "Top-decile lift": top / y_te.mean(),
                "Best parameters": ", ".join(
                    f"{k.replace('model__', '')}={v}" for k, v in gs.best_params_.items()
                ),
            }
        )
        fitted[name] = gs.best_estimator_
        test_scores[name] = p

    results = pd.DataFrame(rows)
    best_name = results.sort_values("CV AUC (train, 5-fold)", ascending=False).iloc[0]["Model"]
    best = fitted[best_name]

    # Calibrate the class-weighted score into a real churn probability using
    # out-of-fold predictions on the training data only (no test leakage).
    oof = cross_val_predict(best, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, y_tr)

    # Interpretable companion model used only to explain individual scores.
    explainer = fitted["Logistic regression"]
    prep = explainer.named_steps["prep"]
    Xt_tr = prep.transform(X_tr)
    Xt_tr = Xt_tr.toarray() if hasattr(Xt_tr, "toarray") else np.asarray(Xt_tr)
    feat_names = prep.get_feature_names_out()

    test_df = X_te.copy()
    test_df["churn"] = y_te.to_numpy()
    test_df["score"] = test_scores[best_name]
    test_df["prob"] = iso.predict(test_df["score"])

    return {
        "results": results,
        "best_name": best_name,
        "best": best,
        "iso": iso,
        "explainer": explainer,
        "feat_names": feat_names,
        "train_mean": Xt_tr.mean(axis=0),
        "test": test_df,
        "test_scores": test_scores,
        "y_te": y_te.to_numpy(),
        "cat_cols": cat_cols,
        "n_train": len(X_tr),
        "n_test": len(X_te),
        "columns": list(X.columns),
    }


def score_customers(art, raw_rows: pd.DataFrame) -> pd.DataFrame:
    """Score customers given in the raw dataset format."""
    df = add_features(clean(raw_rows))
    X = df[art["columns"]]
    s = art["best"].predict_proba(X)[:, 1]
    out = df.copy()
    out["RiskScore"] = s
    out["ChurnProbability"] = art["iso"].predict(s)
    return out


def explain_customer(art, one_row: pd.DataFrame, top=6):
    """Per-feature push on churn risk versus the average customer (log-odds)."""
    df = add_features(clean(one_row))[art["columns"]]
    Xt = art["explainer"].named_steps["prep"].transform(df)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
    coef = art["explainer"].named_steps["model"].coef_[0]
    contrib = coef * (Xt[0] - art["train_mean"])
    names = [
        n.replace("num__", "").replace("cat__", "").replace("_", ": ", 1)
        for n in art["feat_names"]
    ]
    names = [{"tenure": "Tenure", "MonthlyCharges": "Monthly charge",
              "TotalCharges": "Total charges", "AddOnCount": "Add-on services",
              "AvgMonthlySpend": "Average monthly spend"}.get(n, n) for n in names]
    exp = pd.DataFrame({"factor": names, "impact": contrib})
    exp = exp[exp["impact"].abs() > 0.02]
    exp = exp.reindex(exp["impact"].abs().sort_values(ascending=False).index).head(top)
    return exp.sort_values("impact")


def risk_tier(prob):
    if prob >= 0.50:
        return "HIGH RISK", RED, "Contact now. Offer a contract upgrade or a bundled add-on discount."
    if prob >= 0.25:
        return "MEDIUM RISK", "#E9A23B", "Monitor. Include in the next proactive-care or loyalty campaign."
    return "LOW RISK", TEAL, "No action needed. Keep the service experience stable."


# --------------------------------------------------------------------------
# Load everything
# --------------------------------------------------------------------------
data = load_data()
art = train_models()
test = art["test"]
results = art["results"]
best_row = results[results["Model"] == art["best_name"]].iloc[0]
base_rate = (data["Churn"] == "Yes").mean()

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.title("Customer Churn Risk and Retention Targeting")
st.caption(
    "QM389 Individual Project | Abhinav Karra | IBM Telco Customer Churn dataset "
    f"({len(data):,} customers). Decision support for the retention manager: "
    "who is likely to leave, why, and who to contact first."
)

tab_over, tab_predict, tab_target, tab_model = st.tabs(
    [
        "1. Why customers leave",
        "2. Score a customer",
        "3. Plan a campaign",
        "4. Model and evidence",
    ]
)

# ==========================================================================
# TAB 1: descriptive drivers (RQ1)
# ==========================================================================
with tab_over:
    churned = data[data["Churn"] == "Yes"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(data):,}")
    c2.metric("Churn rate", f"{base_rate:.1%}")
    c3.metric(
        "Annualised revenue lost",
        f"${churned['MonthlyCharges'].sum() * 12 / 1e6:.2f}M",
        help="Monthly charges of churned customers x 12",
    )
    c4.metric(
        "Median tenure: churned vs stayed",
        f"{churned['tenure'].median():.0f} vs {data[data['Churn'] == 'No']['tenure'].median():.0f} mo",
    )

    # Effect sizes (RQ1)
    work = data.copy()
    work["Tenure band"] = pd.cut(
        work["tenure"], [-1, 12, 24, 36, 48, 60, 72],
        labels=["0-12", "13-24", "25-36", "37-48", "49-60", "61-72"],
    )
    work["Monthly charge band"] = pd.cut(
        work["MonthlyCharges"], [0, 30, 50, 70, 90, 200],
        labels=["<30", "30-50", "50-70", "70-90", "90+"],
    )
    cats = [
        c for c in data.columns
        if c not in ["customerID", "Churn", "tenure", "MonthlyCharges", "TotalCharges"]
    ] + ["Tenure band", "Monthly charge band"]
    eff = []
    for c in cats:
        v, p = cramers_v(work[c].astype(str), work["Churn"])
        eff.append({"Factor": c, "Cramér's V": v, "p-value": p})
    eff = pd.DataFrame(eff).sort_values("Cramér's V", ascending=False)

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("What separates leavers from stayers (RQ1)")
        top = eff.head(10).sort_values("Cramér's V")
        fig = go.Figure(
            go.Bar(
                x=top["Cramér's V"], y=top["Factor"], orientation="h",
                marker_color=[NAVY if i >= len(top) - 5 else GREY for i in range(len(top))],
                text=[f"{v:.2f}" for v in top["Cramér's V"]], textposition="outside",
            )
        )
        fig.update_layout(
            height=380, margin=dict(l=0, r=30, t=10, b=0),
            xaxis_title="Strength of association with churn (Cramér's V)",
            xaxis_range=[0, top["Cramér's V"].max() * 1.18],
            plot_bgcolor="white",
        )
        show(fig)
        g = eff[eff["Factor"] == "gender"].iloc[0]
        g_v, g_p = g["Cramér's V"], g["p-value"]
        top5 = ", ".join(eff.head(5)["Factor"])
        takeaway(
            f"Top 5 drivers (dark bars): {top5}. "
            f"Gender has no signal (V = {g_v:.2f}, p = {g_p:.2f})."
        )
    with right:
        st.subheader("Explore any factor")
        factor = st.selectbox(
            "Compare churn rate by:",
            ["Contract", "Tenure band", "InternetService", "PaymentMethod", "TechSupport",
             "OnlineSecurity", "Monthly charge band", "SeniorCitizen", "PaperlessBilling",
             "Partner", "Dependents"],
        )
        rate = (
            work.groupby(factor, observed=True)["Churn"]
            .apply(lambda s: (s == "Yes").mean())
            .reset_index(name="rate")
        )
        rate[factor] = rate[factor].astype(str)
        fig = go.Figure(
            go.Bar(
                x=rate[factor], y=rate["rate"],
                marker_color=[RED if r > base_rate else TEAL for r in rate["rate"]],
                text=[f"{r:.0%}" for r in rate["rate"]], textposition="outside",
            )
        )
        fig.add_hline(
            y=base_rate, line_dash="dash", line_color=GREY,
            annotation_text=f"Average {base_rate:.1%}",
        )
        fig.update_layout(
            height=380, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white",
            yaxis=dict(tickformat=".0%", range=[0, max(rate["rate"].max() * 1.2, 0.1)]),
        )
        show(fig)
        takeaway("Red bars churn above the company average, teal bars below it.")

    m2m = data[data["Contract"] == "Month-to-month"]
    first_year = data[(data["tenure"] <= 12) & (data["Contract"] == "Month-to-month")]
    st.markdown(
        f"**Reading the pattern.** Month-to-month customers churn at "
        f"{(m2m['Churn'] == 'Yes').mean():.0%}, against "
        f"{(data[data['Contract'] == 'Two year']['Churn'] == 'Yes').mean():.0%} on two-year contracts. "
        f"Customers in their first year on a month-to-month plan ({len(first_year):,} people) "
        f"churn at {(first_year['Churn'] == 'Yes').mean():.0%}. These are the first customers "
        f"to protect."
    )

# ==========================================================================
# TAB 2: score one customer (RQ2) + bulk scoring
# ==========================================================================
PRESETS = {
    "high": dict(
        tenure=3, contract="Month-to-month", internet="Fiber optic", payment="Electronic check",
        monthly=85.0, phone="Yes", lines="No", security="No", backup="No", protection="No",
        support="No", tv="Yes", movies="Yes", paperless="Yes", senior="No", partner="No",
        dependents="No", gender="Male",
    ),
    "low": dict(
        tenure=60, contract="Two year", internet="DSL", payment="Bank transfer (automatic)",
        monthly=62.0, phone="Yes", lines="Yes", security="Yes", backup="Yes", protection="Yes",
        support="Yes", tv="No", movies="No", paperless="No", senior="No", partner="Yes",
        dependents="Yes", gender="Female",
    ),
}


def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[f"f_{k}"] = v


for k, v in PRESETS["high"].items():
    st.session_state.setdefault(f"f_{k}", v)

with tab_predict:
    st.subheader("Score a customer (RQ2)")
    st.write(
        "Enter a customer's profile, or load an example, to see their churn risk, "
        "the reasons behind it, and the recommended action."
    )
    b1, b2, _ = st.columns([1, 1, 4])
    b1.button("Load high-risk example", on_click=apply_preset, args=("high",))
    b2.button("Load loyal example", on_click=apply_preset, args=("low",))

    form_col, result_col = st.columns([1.15, 1])
    with form_col:
        a, b, c = st.columns(3)
        tenure = a.slider("Tenure (months)", 0, 72, key="f_tenure")
        contract = b.selectbox(
            "Contract", ["Month-to-month", "One year", "Two year"], key="f_contract"
        )
        monthly = c.number_input(
            "Monthly charge ($)", 15.0, 130.0, step=1.0, key="f_monthly"
        )
        a, b, c = st.columns(3)
        internet = a.selectbox(
            "Internet service", ["DSL", "Fiber optic", "No"], key="f_internet"
        )
        payment = b.selectbox(
            "Payment method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)",
             "Credit card (automatic)"],
            key="f_payment",
        )
        paperless = c.selectbox("Paperless billing", ["Yes", "No"], key="f_paperless")

        has_net = internet != "No"
        no_net = "No internet service"
        opts = ["Yes", "No"]
        # Add-ons only apply when the customer has internet service
        a, b, c = st.columns(3)
        if has_net:
            security = a.selectbox("Online security", opts, key="f_security")
            backup = b.selectbox("Online backup", opts, key="f_backup")
            protection = c.selectbox("Device protection", opts, key="f_protection")
            a, b, c = st.columns(3)
            support = a.selectbox("Tech support", opts, key="f_support")
            tv = b.selectbox("Streaming TV", opts, key="f_tv")
            movies = c.selectbox("Streaming movies", opts, key="f_movies")
        else:
            security = backup = protection = support = tv = movies = no_net
            st.info("No internet service: add-on services do not apply.")

        a, b, c = st.columns(3)
        phone = a.selectbox("Phone service", ["Yes", "No"], key="f_phone")
        lines = b.selectbox(
            "Multiple lines", ["Yes", "No"] if phone == "Yes" else ["No phone service"],
            key="f_lines" if phone == "Yes" else "f_lines_np",
        )
        senior = c.selectbox("Senior citizen", ["No", "Yes"], key="f_senior")
        a, b, c = st.columns(3)
        partner = a.selectbox("Partner", ["Yes", "No"], key="f_partner")
        dependents = b.selectbox("Dependents", ["No", "Yes"], key="f_dependents")
        gender = c.selectbox("Gender", ["Female", "Male"], key="f_gender")

    one = pd.DataFrame(
        [{
            "customerID": "demo", "gender": gender, "SeniorCitizen": senior,
            "Partner": partner, "Dependents": dependents, "tenure": tenure,
            "PhoneService": phone, "MultipleLines": lines,
            "InternetService": "No" if internet == "No" else internet,
            "OnlineSecurity": security, "OnlineBackup": backup,
            "DeviceProtection": protection, "TechSupport": support,
            "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
            "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly, "TotalCharges": round(tenure * monthly, 2),
            "Churn": "No",
        }]
    )
    scored = score_customers(art, one).iloc[0]
    prob = float(scored["ChurnProbability"])
    label, colour, action = risk_tier(prob)
    percentile = (test["score"] < scored["RiskScore"]).mean()

    with result_col:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number", value=prob * 100,
                number={"suffix": "%", "font": {"size": 34}},
                title={"text": "Estimated churn probability"},
                gauge={
                    "axis": {"range": [0, 100]}, "bar": {"color": colour},
                    "steps": [
                        {"range": [0, 25], "color": "#E3F3F1"},
                        {"range": [25, 50], "color": "#FBEFD9"},
                        {"range": [50, 100], "color": "#F8DDE1"},
                    ],
                },
            )
        )
        gauge.update_layout(height=270, margin=dict(l=30, r=30, t=60, b=20))
        show(gauge)
        st.markdown(
            f'<div class="tier" style="background:{colour}">{label}: {action}</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"Riskier than {percentile:.0%} of held-out customers. "
            f"Average customer: {base_rate:.1%}."
        )
        exp = explain_customer(art, one)
        fig = go.Figure(
            go.Bar(
                x=exp["impact"], y=exp["factor"], orientation="h",
                marker_color=[RED if v > 0 else TEAL for v in exp["impact"]],
            )
        )
        fig.update_layout(
            title="Why: what pushes this customer's risk up (red) or down (teal)",
            height=300, margin=dict(l=0, r=0, t=40, b=0), plot_bgcolor="white",
            xaxis_title="Effect on risk versus the average customer",
        )
        show(fig)

    st.divider()
    st.subheader("Score a whole customer list")
    st.write(
        "Upload a CSV in the same format as the Telco dataset. You get every customer "
        "ranked by churn risk, ready for the retention team."
    )
    up = st.file_uploader("Customer CSV", type="csv")
    if up is not None:
        try:
            raw_up = pd.read_csv(up)
            if "customerID" not in raw_up.columns:
                raw_up.insert(0, "customerID", range(1, len(raw_up) + 1))
            out = score_customers(art, raw_up)
            out["Risk tier"] = out["ChurnProbability"].apply(lambda p: risk_tier(p)[0])
            show_cols = ["customerID", "Contract", "tenure", "MonthlyCharges",
                         "ChurnProbability", "Risk tier"]
            out = out.sort_values("ChurnProbability", ascending=False)
            st.dataframe(
                out[show_cols].head(200).style.format({"ChurnProbability": "{:.0%}"}),
                hide_index=True,
            )
            st.download_button(
                "Download ranked list", out[show_cols].to_csv(index=False),
                "churn_risk_ranked.csv", "text/csv",
            )
        except Exception as exc:
            st.error(f"Could not score this file. Check the column names. ({exc})")

# ==========================================================================
# TAB 3: campaign planner (RQ3)
# ==========================================================================
with tab_target:
    st.subheader("Plan a retention campaign (RQ3)")
    st.write(
        "Choose how many customers you can afford to contact. The tool shows how many "
        "likely churners that reaches and what the campaign is worth. Results come "
        "from customers the model never saw during training."
    )

    avg_value = float(churned["MonthlyCharges"].mean() * 12)
    p1, p2, p3, p4 = st.columns(4)
    budget_pct = p1.slider("Share of customers contacted", 1, 100, 20, format="%d%%")
    cost = p2.number_input(
        "Cost per contact ($)", 1.0, 300.0, 60.0, step=5.0,
        help="Outreach plus the retention offer (call, discount, upgrade).",
    )
    value = p3.number_input(
        "Annual value of a retained customer ($)", 100.0, 5000.0, round(avg_value, 0), step=50.0,
        help="Default: average annual revenue of a churned customer in this data.",
    )
    save_rate = p4.slider("Offer success rate", 5, 80, 30, format="%d%%")

    n_te = len(test)
    ranked = test.sort_values("score", ascending=False).reset_index(drop=True)
    cum_churn = ranked["churn"].cumsum().to_numpy()
    total_churn = ranked["churn"].sum()
    scale = len(data) / n_te  # scale hold-out results to the full customer base

    def campaign(pct):
        k = max(1, int(round(n_te * pct / 100)))
        caught = cum_churn[k - 1]
        net = (caught * save_rate / 100 * value - k * cost) * scale
        return k, caught, net

    k, caught, net = campaign(budget_pct)
    contacted_full = int(round(k * scale))
    caught_full = int(round(caught * scale))
    lift = (caught / k) / (total_churn / n_te)

    grid = np.arange(1, 101)
    nets = np.array([campaign(g)[2] for g in grid])
    best_pct = int(grid[nets.argmax()])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Customers contacted", f"{contacted_full:,}")
    m2.metric(
        "Churners reached", f"{caught_full:,}",
        f"{caught / total_churn:.0%} of all churners",
    )
    m3.metric("Lift vs random", f"{lift:.1f}x", help="How much better than contacting at random")
    m4.metric("Estimated net value", f"${net:,.0f}", help="Saved revenue minus contact cost, full customer base")

    takeaway(
        f"Contacting the top {budget_pct}% reaches {caught / total_churn:.0%} of churners "
        f"(random contact would reach {budget_pct}%). With these assumptions the most "
        f"profitable campaign contacts about <b>{best_pct}%</b> of customers "
        f"(net ${nets.max():,.0f})."
    )

    left, right = st.columns(2)
    with left:
        x = np.concatenate([[0], np.arange(1, n_te + 1) / n_te * 100])
        yv = np.concatenate([[0], cum_churn / total_churn * 100])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x, y=yv, name="Model targeting", line=dict(color=NAVY, width=3)))
        fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], name="Random contact",
                                 line=dict(color=GREY, dash="dash")))
        fig.add_trace(go.Scatter(x=[budget_pct], y=[caught / total_churn * 100], mode="markers",
                                 marker=dict(color=RED, size=12), name="Your selection"))
        fig.update_layout(
            title="Share of churners reached", height=360, plot_bgcolor="white",
            xaxis_title="% of customers contacted (highest risk first)",
            yaxis_title="% of churners reached", margin=dict(l=0, r=0, t=40, b=0),
            legend=dict(orientation="h", y=-0.25),
        )
        show(fig)
    with right:
        fig = go.Figure(go.Scatter(x=grid, y=nets, line=dict(color=TEAL, width=3), name="Net value"))
        fig.add_trace(go.Scatter(x=[budget_pct], y=[net], mode="markers",
                                 marker=dict(color=RED, size=12), name="Your selection"))
        fig.add_trace(go.Scatter(x=[best_pct], y=[nets.max()], mode="markers",
                                 marker=dict(color=NAVY, size=12, symbol="star"), name="Best"))
        fig.update_layout(
            title="Estimated net value by campaign size", height=360, plot_bgcolor="white",
            xaxis_title="% of customers contacted", yaxis_title="Net value ($)",
            margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h", y=-0.25),
        )
        show(fig)

    st.subheader("Risk deciles")
    ranked["Decile"] = (np.arange(n_te) * 10 // n_te) + 1
    dec = ranked.groupby("Decile").agg(
        Customers=("churn", "size"), Churners=("churn", "sum"), ChurnRate=("churn", "mean")
    ).reset_index()
    dec["Lift"] = dec["ChurnRate"] / (total_churn / n_te)
    dec["Cumulative capture"] = dec["Churners"].cumsum() / total_churn
    st.dataframe(
        dec.style.format({"ChurnRate": "{:.0%}", "Lift": "{:.1f}x", "Cumulative capture": "{:.0%}"}),
        hide_index=True,
    )

    st.subheader("Priority contact list")
    top_n = st.slider("Show top N customers", 10, 200, 25)
    lst = ranked.head(top_n)[
        ["Contract", "tenure", "InternetService", "PaymentMethod", "MonthlyCharges", "prob"]
    ].rename(columns={"prob": "Churn probability", "tenure": "Tenure (months)"})
    st.dataframe(
        lst.style.format({"Churn probability": "{:.0%}", "MonthlyCharges": "${:.2f}"}),
        hide_index=True,
    )
    st.caption(
        "Assumptions are editable inputs, not facts from the data: contact cost, offer "
        "success rate and customer value should be replaced with the company's own figures."
    )

# ==========================================================================
# TAB 4: model evidence
# ==========================================================================
with tab_model:
    st.subheader("Model performance (hold-out test set)")
    tgt_auc = best_row["Test AUC"] >= 0.80
    tgt_rec = best_row["Churn recall"] >= 0.70
    tgt_lift = best_row["Top-decile lift"] >= 2.5
    s1, s2, s3 = st.columns(3)
    s1.metric("Test AUC (target 0.80)", f"{best_row['Test AUC']:.3f}", "Target met" if tgt_auc else "Below target")
    s2.metric("Churn recall (target 70%)", f"{best_row['Churn recall']:.0%}", "Target met" if tgt_rec else "Below target")
    s3.metric("Top-decile lift (target 2.5x)", f"{best_row['Top-decile lift']:.2f}x", "Target met" if tgt_lift else "Below target")
    st.caption(f"Selected model: {art['best_name']} (highest cross-validated AUC). "
               f"Train {art['n_train']:,} customers, test {art['n_test']:,}, stratified split, seed {SEED}.")

    disp = results.copy()
    st.dataframe(
        disp.style.format({
            "CV AUC (train, 5-fold)": "{:.3f}", "Test AUC": "{:.3f}", "Churn recall": "{:.0%}",
            "Precision": "{:.0%}", "Top-decile lift": "{:.2f}x",
        }),
        hide_index=True,
    )
    takeaway(
        "All three models perform almost identically (AUC about 0.85). The signal is in the "
        "data, not in model complexity, so the simplest model is a fair choice when "
        "explainability matters."
    )

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        palette = {"Logistic regression": NAVY, "Random forest": TEAL, "Gradient boosting": RED}
        for name, p in art["test_scores"].items():
            fpr, tpr, _ = roc_curve(art["y_te"], p)
            fig.add_trace(go.Scatter(x=fpr, y=tpr, name=name, line=dict(color=palette[name], width=2)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Chance", line=dict(color=GREY, dash="dash")))
        fig.update_layout(
            title="ROC curves", height=360, plot_bgcolor="white",
            xaxis_title="False positive rate", yaxis_title="True positive rate",
            margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h", y=-0.25),
        )
        show(fig)
    with right:
        pred = (test["score"] >= 0.5).astype(int)
        cm = confusion_matrix(test["churn"], pred)
        fig = go.Figure(
            go.Heatmap(
                z=cm, x=["Predicted stay", "Predicted churn"], y=["Actually stayed", "Actually churned"],
                text=cm, texttemplate="%{text}", colorscale=[[0, "#F6F8FB"], [1, NAVY]], showscale=False,
            )
        )
        fig.update_layout(
            title="Confusion matrix (threshold 0.5)", height=360,
            margin=dict(l=0, r=0, t=40, b=0), yaxis=dict(autorange="reversed"),
        )
        show(fig)

    st.markdown("**How it works**")
    st.markdown(
        f"""
- **Data:** IBM Telco Customer Churn, {len(data):,} customers, 21 variables. Wrangling: 11 blank `TotalCharges` set to 0 (all new customers), `SeniorCitizen` recoded to Yes/No, `customerID` dropped, no rows removed.
- **Features:** one-hot encoded categories, scaled numerics, plus two engineered features from the mid-term plan: add-on service count and average monthly spend.
- **Models:** logistic regression (benchmark), random forest and gradient boosting, tuned with stratified 5-fold cross-validation on the training set, class-weighted for the 26.5% churn imbalance.
- **Probability:** the class-weighted score is converted to a calibrated churn probability with isotonic regression fitted on out-of-fold training predictions.
- **Explanations:** the reasons shown for a single customer come from the logistic regression coefficients, measured against the average customer.
- **Limits:** one snapshot of sample data, so the results show association, not cause. Precision is about 50%: roughly half of the customers flagged at the default threshold would not have left, which is why the campaign planner sets contact size by cost.
        """
    )
