"""Flight Delay Prediction | Streamlit app for the UAP machine learning project.

Run: python -m streamlit run app.py
Place only your own trained .joblib files and evaluation CSV/PNG files in output_tuning/.
"""
import json
from datetime import date, time
from html import escape
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AeroPredict | Flight Delay", page_icon="✈", layout="wide")

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "output_tuning" if (BASE / "output_tuning").is_dir() else BASE / "output"
DATASET_URL = "https://www.kaggle.com/datasets/usdot/flight-delays"
MODELS = {
    "Random Forest": "random_forest_flight_delay.joblib",
    "XGBoost": "xgboost_flight_delay.joblib",
}
METRICS = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
COLORS = {"Random Forest": "#8fa7ff", "XGBoost": "#c5fa76"}
FEATURES = [
    "MONTH", "DAY", "DAY_OF_WEEK", "AIRLINE", "ORIGIN_AIRPORT",
    "DESTINATION_AIRPORT", "SCHEDULED_TIME", "DISTANCE",
    "SCHEDULED_DEP_HOUR", "SCHEDULED_DEP_MINUTE", "SCHEDULED_ARR_HOUR",
]
AIRLINES = {
    "AA": "American Airlines", "AS": "Alaska Airlines", "B6": "JetBlue",
    "DL": "Delta Air Lines", "EV": "Atlantic Southeast/ExpressJet",
    "F9": "Frontier Airlines", "HA": "Hawaiian Airlines", "MQ": "American Eagle",
    "NK": "Spirit Airlines", "OO": "SkyWest Airlines", "UA": "United Airlines",
    "US": "US Airways", "VX": "Virgin America", "WN": "Southwest Airlines",
}

# Theme stays inside app.py: no Webflow assets, paid templates or external fonts.
st.markdown("""
<style>
:root { --bg:#080d17; --panel:#111b2b; --line:#28354a; --text:#f1f5fa;
 --muted:#aab7cb; --accent:#c5fa76; --blue:#8fa7ff; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
 background:radial-gradient(ellipse at 75% -5%,#182841 0%,#080d17 45%);
 color:var(--text); }
[data-testid="stHeader"] {background:transparent;}
[data-testid="stToolbar"] {right:1rem;}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display:none;}
.block-container {max-width:1160px;padding:3.1rem 2.2rem 2.6rem;}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp p,.stApp label,
.stApp [data-testid="stWidgetLabel"] p {color:var(--text);}
.stApp h1,.stApp h2,.stApp h3 {letter-spacing:-.035em;font-weight:700;}
.stApp p {line-height:1.65;}
.stApp a {color:#c5fa76;}
[data-testid="stWidgetLabel"] svg,[data-baseweb="input"] svg,[data-baseweb="select"] svg {color:#b9c7dc!important;fill:currentColor;}
[data-testid="stNumberInput"] button {background:#16243a!important;color:#eaf0fa!important;}
[data-testid="stNumberInput"] button svg {fill:currentColor;color:#eaf0fa!important;}
[data-testid="stCaptionContainer"] p, small {color:var(--muted)!important;}
div[data-testid="stRadio"] [role="radiogroup"] {
 display:flex;flex-wrap:wrap;align-items:center;gap:.35rem;background:#0f1929;
 padding:.38rem;border:1px solid #26354c;border-radius:15px;
}
div[data-testid="stRadio"] label {margin:0!important;padding:.48rem .85rem;
 border-radius:9px;min-height:42px;cursor:pointer;}
div[data-testid="stRadio"] label:hover {background:#26334b;}
div[data-testid="stRadio"] label:has(input:checked) {background:#34445a;}
div[data-testid="stRadio"] label:has(input:checked) p {color:var(--accent)!important;font-weight:650;}
div[data-testid="stRadio"] label p {white-space:nowrap;font-size:.91rem;}
div[data-testid="stRadio"] label > div:first-child {opacity:0;width:0!important;min-width:0!important;margin:0!important;}
div[data-testid="stRadio"] label:focus-within {outline:2px solid var(--accent);}
div[data-testid="stForm"] {border:1px solid var(--line);border-radius:20px;
 padding:1.35rem;background:linear-gradient(140deg,#111c2e,#0d1727);}
div[data-baseweb="input"], div[data-baseweb="select"] > div,
div[data-baseweb="base-input"], div[data-baseweb="textarea"] {
 background:#0a1322!important;border-color:#34435a!important;color:#f1f5fa!important;
 border-radius:10px!important;}
input,textarea,[data-baseweb="select"] span {color:#f1f5fa!important;}
input::placeholder {color:#aab7cb!important;}
[data-baseweb="popover"],[data-baseweb="menu"],[role="listbox"] {background:#152238!important;color:#f1f5fa!important;}
[data-baseweb="popover"] li,[role="option"],[data-baseweb="calendar"] {color:#f1f5fa!important;background:#152238!important;}
[role="option"]:hover {background:#33445e!important;}
.stButton button, .stFormSubmitButton button, .stDownloadButton button {
 border:1px solid #41516b!important;border-radius:10px!important;min-height:46px;
 color:#eaf0fa!important;background:#172438!important;transition:background .17s,transform .17s;
 font-weight:650;
}
.stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"], .stFormSubmitButton button[kind="primaryFormSubmit"], .stFormSubmitButton button[data-testid="stBaseButton-primaryFormSubmit"] {
 background:var(--accent)!important;color:#11210b!important;border-color:var(--accent)!important;
}
.stButton button[kind="primary"] p, .stFormSubmitButton button[kind="primary"] p, .stFormSubmitButton button[kind="primaryFormSubmit"] p, .stFormSubmitButton button[data-testid="stBaseButton-primaryFormSubmit"] p {color:#11210b!important;}
.stButton button:hover, .stFormSubmitButton button:hover,.stDownloadButton button:hover {
 filter:brightness(1.12);transform:translateY(-1px);}
.stButton button:focus-visible, .stFormSubmitButton button:focus-visible {outline:2px solid #fff;}
[data-testid="stMetric"] {background:#111b2b;border:1px solid var(--line);border-radius:14px;padding:1rem;}
[data-testid="stMetricValue"] {color:#f1f5fa;}
[data-testid="stMetricLabel"] p {color:#aab7cb!important;}
[data-testid="stExpander"] details {background:#111b2b;border:1px solid #29384d;}
[data-testid="stExpander"] summary {color:#f1f5fa;}
[data-testid="stAlert"] {border-radius:12px;}
hr {border-color:#28354a!important;}
.brand{display:flex;gap:12px;align-items:center;margin-bottom:.4rem;}
.brand-mark{display:grid;place-items:center;width:43px;height:43px;border:1px solid #6f923c;
 border-radius:12px;background:#c5fa76;color:#15240a;font-size:25px;font-weight:bold;flex:none;}
.brand-name{font-size:21px;font-weight:800;letter-spacing:-.045em;line-height:1.1;}
.brand-sub{font-size:11px;color:#aab7cb;margin-top:4px;letter-spacing:.05em;}
.hero{display:grid;grid-template-columns:1.05fr .95fr;gap:34px;align-items:center;
 overflow:hidden;position:relative;border:1px solid #32435d;border-radius:26px;
 background:radial-gradient(ellipse at 90% 10%,#34455d 0%,#111c2e 40%,#0b1322 78%);
 padding:clamp(22px,4vw,52px);margin:.7rem 0 .5rem;min-height:380px;}
.hero h1 {font-size:clamp(2.4rem,5.7vw,4.45rem);line-height:1.02;margin:0 0 19px;padding:0;
 letter-spacing:-.07em;font-weight:760;}
.hero h1 em {font-style:normal;color:var(--accent);}
.hero p{color:#bbc9dc;max-width:490px;font-size:1.04rem;margin:0;line-height:1.65;}
.kicker{color:#b8ce9b;font-size:.72rem;letter-spacing:.15em;font-weight:700;text-transform:uppercase;
 margin-bottom:14px;}
.board{border:1px solid #53637c;border-radius:20px;padding:22px;
 background:linear-gradient(155deg,rgba(21,35,56,.97),rgba(8,15,27,.98));
 box-shadow:0 20px 60px #050b15aa;min-width:0;}
.board-header{display:flex;justify-content:space-between;gap:12px;align-items:center;
 border-bottom:1px solid #354460;padding-bottom:14px;margin-bottom:17px;}
.board-title{font-size:1.05rem;font-weight:760;}
.live-label{font:600 10px system-ui;color:#d0edab;background:#263a2b;border:1px solid #39523d;
 padding:5px 8px;border-radius:99px;text-align:center;white-space:nowrap;}
.route{display:grid;grid-template-columns:auto 1fr auto;gap:12px;align-items:center;margin:16px 0 20px;}
.airport-code{font-size:clamp(1.6rem,3vw,2.4rem);font-weight:800;letter-spacing:-.07em;line-height:1;}
.airport-caption{font-size:.7rem;color:#aab7cb;margin-top:6px;}
.runway {height:38px;position:relative;display:flex;align-items:center;justify-content:center;}
.runway:before{content:"";height:1px;border-top:2px dashed #6e849e;width:100%;position:absolute;}
.plane-symbol{z-index:1;font-size:25px;color:#c5fa76;background:#152136;padding:0 6px;transform:rotate(0deg);}
.board-desc{color:#aab7cb;font-size:.78rem;line-height:1.6;}
.comparison-mini{border-top:1px solid #32445e;padding-top:13px;margin-top:12px;}
.bar-label{display:flex;justify-content:space-between;align-items:center;gap:6px;color:#dce5f4;
 font-size:.87rem;margin:12px 0 6px;}
.bar-track {height:9px;background:#2a364a;border-radius:8px;overflow:hidden;}
.bar-fill{height:100%;border-radius:8px;max-width:100%;min-width:0;}
.stat-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:12px 0 23px;}
.stat{background:#111b2b;border:1px solid #28354a;border-radius:16px;padding:18px 20px;min-width:0;}
.stat-label{font-size:.81rem;color:#aab7cb;margin-bottom:8px;line-height:1.4;}
.stat-value{font-size:clamp(1.3rem,3vw,2rem);font-weight:780;letter-spacing:-.05em;color:#f1f5fa;overflow-wrap:anywhere;}
.stat-note{font-size:.76rem;color:#aab7cb;margin-top:6px;line-height:1.45;}
.card-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:12px 0;}
.info-card,.metric-panel{background:#111b2b;border:1px solid #28354a;border-radius:17px;padding:21px;min-width:0;}
.info-card h3,.metric-panel h3{font-size:1.12rem!important;margin:0 0 10px;padding:0;}
.info-card p,.metric-panel p{font-size:.9rem!important;color:#aab7cb;margin:0;}
.section-head{margin:16px 0 0;}
.section-head h1{font-size:clamp(2.1rem,4.5vw,3.3rem);line-height:1.12;margin:0;padding:0 0 8px;}
.section-head p{color:#aab7cb;margin:0 0 4px;}
.result-card{background:linear-gradient(130deg,#17263b,#0e1929);border:1px solid #3e5270;
 border-radius:17px;padding:22px;margin:.5rem 0;min-width:0;}
.result-card h3{margin:7px 0 3px;padding:0;}
.result-card .score{font-size:2.3rem;font-weight:750;letter-spacing:-.05em;margin:12px 0 8px;}
.result-note{font-size:.8rem;color:#b2c0d2;margin-top:12px;line-height:1.5;}
.legend{display:flex;gap:20px;flex-wrap:wrap;margin:10px 0;font-size:.84rem;color:#cbd6e6;}
.legend span:before{content:"";display:inline-block;width:10px;height:10px;border-radius:3px;background:var(--swatch);margin-right:7px;}
.table-wrap{overflow-x:auto;border:1px solid #28354a;border-radius:12px;}
.metrics-table{width:100%;border-collapse:collapse;text-align:right;min-width:620px;background:#111b2b;font-size:.9rem;}
.metrics-table th,.metrics-table td{padding:14px;border-bottom:1px solid #29364a;white-space:nowrap;color:#eaf0fa;}
.metrics-table tr:last-child td{border-bottom:none;}
.metrics-table th{font-size:.78rem;color:#aab7cb;background:#0c1524;font-weight:600;}
.metrics-table th:first-child,.metrics-table td:first-child{text-align:left;}
.best-cell{color:#c5fa76!important;font-weight:750;}
.status-ok{color:#c5fa76;}.status-warn{color:#ffd69a;}
.footer{color:#8e9db4;font-size:.77rem;text-align:center;padding:20px 0 0;line-height:1.5;}
@media(max-width:900px){.hero{gap:22px;padding:30px;}.block-container{padding-left:1.5rem;padding-right:1.5rem;}}
@media(max-width:700px){
 .block-container{padding:2.6rem 1rem 1.4rem;}
 .hero{grid-template-columns:minmax(0,1fr);gap:22px;min-height:auto;padding:23px;border-radius:19px;}
 .hero h1{font-size:clamp(2.45rem,9.7vw,3.6rem);}
 .board{padding:16px;}.stat-grid,.card-grid{grid-template-columns:minmax(0,1fr);gap:10px;}
 .stat{padding:14px 16px;}.stat-value{font-size:1.65rem;}
 div[data-testid="stHorizontalBlock"]{flex-wrap:wrap!important;gap:.75rem!important;}
 div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]{width:100%!important;flex:1 1 100%!important;min-width:0!important;}
 div[data-testid="stForm"]{padding:1rem;}
 div[data-testid="stRadio"] label{padding:.42rem .58rem;}
 div[data-testid="stRadio"] label p{font-size:.83rem;}
 .board-header{flex-wrap:wrap;}.live-label{white-space:normal;}
}
@media(prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important;scroll-behavior:auto!important;}}
</style>
""", unsafe_allow_html=True)


def html(content):
    # Only call with trusted markup and escaped user/data values.
    st.markdown(content, unsafe_allow_html=True)


def locate(filename):
    """Always use one experiment folder; never mix old and new artifacts."""
    return OUTPUT / filename


@st.cache_resource
def load_model(path, modified):
    # Joblib is only for the user's own, trusted trained artifacts.
    return joblib.load(path)


@st.cache_data
def read_evaluation(path, modified):
    df = pd.read_csv(path)
    if "Model" not in df.columns:
        raise ValueError("Kolom Model tidak ditemukan.")
    if not set(METRICS).issubset(df.columns):
        raise ValueError("Kolom metrik yang diperlukan belum lengkap.")
    df = df.set_index("Model").loc[list(MODELS), METRICS].apply(pd.to_numeric, errors="raise")
    if df.index.has_duplicates or df.isna().any().any() or not ((df >= 0) & (df <= 1)).all().all():
        raise ValueError("Nilai metrik perlu berada di antara 0 dan 1 tanpa data kosong.")
    return df


def get_evaluation():
    path = locate("hasil_evaluasi_model.csv")
    if not path.is_file():
        return None, f"Letakkan hasil_evaluasi_model.csv di folder {OUTPUT.name}."
    try:
        return read_evaluation(str(path), path.stat().st_mtime_ns), None
    except Exception as exc:
        return None, f"CSV evaluasi tidak dapat dibaca: {exc}"


@st.cache_data
def read_comparison(path, modified):
    df = pd.read_csv(path)
    required = ["Model", "Varian"] + METRICS
    if not set(required).issubset(df.columns):
        raise ValueError("Kolom Model, Varian, atau metrik belum lengkap.")
    frame = df.set_index(["Model", "Varian"])[METRICS]
    expected = pd.MultiIndex.from_product([list(MODELS), ["Baseline", "Tuned"]], names=["Model", "Varian"])
    if frame.index.has_duplicates or not expected.isin(frame.index).all():
        raise ValueError("Empat kombinasi model dan varian harus lengkap dan tidak duplikat.")
    frame = frame.reindex(expected).apply(pd.to_numeric, errors="raise")
    if frame.isna().any().any() or not ((frame >= 0) & (frame <= 1)).all().all():
        raise ValueError("Semua nilai metrik harus berada di antara 0 dan 1.")
    return frame


@st.cache_data
def read_selection(path, modified):
    df = pd.read_csv(path)
    columns = ["Metrik CV", "Baseline CV", "Tuned CV", "Varian terpilih"]
    if not set(["Model"] + columns).issubset(df.columns):
        raise ValueError("Kolom pemilihan model belum lengkap.")
    frame = df.set_index("Model").loc[list(MODELS), columns].copy()
    if frame.index.has_duplicates:
        raise ValueError("Nama model tidak boleh duplikat.")
    vals = frame[["Baseline CV", "Tuned CV"]].apply(pd.to_numeric, errors="raise")
    if vals.isna().any().any() or not ((vals >= 0) & (vals <= 1)).all().all():
        raise ValueError("Skor CV tidak valid.")
    frame[["Baseline CV", "Tuned CV"]] = vals
    if not frame["Varian terpilih"].isin(["Baseline", "Tuned"]).all():
        raise ValueError("Varian terpilih tidak valid.")
    return frame


@st.cache_data
def read_training_info(path, modified):
    with open(path, encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("Metadata training bukan objek JSON.")
    return value


def optional_artifact(filename, reader):
    path = locate(filename)
    if not path.is_file():
        return None, f"{filename} belum tersedia di {OUTPUT.name}/."
    try:
        return reader(str(path), path.stat().st_mtime_ns), None
    except Exception as exc:
        return None, f"{filename} tidak dapat dibaca: {exc}"


def format_count(value):
    try:
        return f"{int(value):,}".replace(",", ".")
    except (ValueError, TypeError, OverflowError):
        return "—"


def display_variant(name, selection):
    if selection is not None:
        return f"{name} ({selection.loc[name, 'Varian terpilih']})"
    return name


def show_tuning(comparison, comp_error, selection, selection_error, evaluation):
    st.subheader("Dampak hyperparameter tuning")
    if comparison is None:
        st.info(comp_error)
    else:
        metrics_choice = st.selectbox("Metrik sebelum dan sesudah tuning", METRICS, key="tuning_metric")
        cards = []
        for name in MODELS:
            baseline = float(comparison.loc[(name, "Baseline"), metrics_choice])
            tuned = float(comparison.loc[(name, "Tuned"), metrics_choice])
            delta = (tuned - baseline) * 100
            color = "#c5fa76" if delta > 0 else "#ffd69a" if delta < 0 else "#aab7cb"
            desc = "naik" if delta > 0 else "turun" if delta < 0 else "tetap"
            cards.append(
                f'<div class="metric-panel"><h3>{escape(name)}</h3><p>{escape(metrics_choice)} pada data uji</p>'
                + bar("Sebelum tuning", baseline, "#8fa7ff")
                + bar("Sesudah tuning", tuned, "#c5fa76")
                + f'<div style="color:{color};font-weight:700;margin-top:15px">{delta:+.2f} pp · {desc}</div></div>'
            )
        html('<div class="card-grid">' + "".join(cards) + '</div>')
        st.caption("pp = poin persentase. Semua perbandingan berasal dari test set yang sama dalam notebook tuning.")
        table = comparison.copy().mul(100).round(2).add_suffix(" (%)").reset_index()
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Unduh perbandingan tuning CSV", comparison.to_csv().encode("utf-8"),
                           file_name="hasil_perbandingan_tuning.csv", mime="text/csv")
        for name in MODELS:
            acc_delta = (comparison.loc[(name, "Tuned"), "Accuracy"] -
                         comparison.loc[(name, "Baseline"), "Accuracy"]) * 100
            f1_delta = (comparison.loc[(name, "Tuned"), "F1-Score"] -
                        comparison.loc[(name, "Baseline"), "F1-Score"]) * 100
            st.write(f"**{name}:** perubahan Accuracy {acc_delta:+.2f} pp; perubahan F1-Score {f1_delta:+.2f} pp.")
        st.caption("Tuning tidak selalu meningkatkan semua metrik. Model terpilih ditentukan berdasarkan cross-validation, bukan skor test set.")
    st.markdown("#### Pemilihan konfigurasi dengan cross-validation")
    if selection is None:
        st.info(selection_error)
    else:
        cv_table = selection.copy()
        cv_table["Baseline CV (%)"] = (cv_table.pop("Baseline CV") * 100).round(2)
        cv_table["Tuned CV (%)"] = (cv_table.pop("Tuned CV") * 100).round(2)
        cv_table = cv_table[["Metrik CV", "Baseline CV (%)", "Tuned CV (%)", "Varian terpilih"]].reset_index()
        st.dataframe(cv_table, hide_index=True, width="stretch")
        for name, row in selection.iterrows():
            gap = (row["Tuned CV"] - row["Baseline CV"]) * 100
            st.write(f"**{name}:** {row['Varian terpilih']} terpilih; perubahan skor CV {row['Metrik CV']} {gap:+.2f} pp.")
        if comparison is not None and evaluation is not None:
            mismatch = any(
                abs(float(comparison.loc[(name, selection.loc[name, "Varian terpilih"]), m]) -
                    float(evaluation.loc[name, m])) > 0.00005
                for name in MODELS for m in METRICS
            )
            if mismatch:
                st.warning("Ada perbedaan antara CSV evaluasi terpilih dan CSV perbandingan. Pastikan semua output berasal dari run notebook yang sama.")


def fmt_score(value):
    return f"{value:.2%}"


def bar(label, amount, color):
    return (f'<div class="bar-label"><span>{escape(label)}</span><strong>{fmt_score(amount)}</strong></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{amount*100:.2f}%;background:{color}"></div></div>')


def stat(label, value, note=""):
    return (f'<div class="stat"><div class="stat-label">{escape(label)}</div>'
            f'<div class="stat-value">{escape(value)}</div>'
            f'<div class="stat-note">{escape(note)}</div></div>')


def section(title, subtitle):
    html(f'<div class="section-head"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>')


def jump(page):
    st.session_state["navigation"] = page


def graph(filename, title):
    path = locate(filename)
    if path.is_file():
        st.markdown(f"#### {title}")
        st.image(str(path), width="stretch")
    else:
        st.caption(f"{title}: file {filename} belum tersedia.")


def categories(model, feature):
    """Use the categories learned by the fitted encoder (not guessed codes)."""
    try:
        pre = model.named_steps["preprocessor"]
        columns = list(next(item[2] for item in pre.transformers_ if item[0] == "cat"))
        encoder = pre.named_transformers_["cat"].named_steps["onehot"]
        values = encoder.categories_[columns.index(feature)]
        return sorted({str(v) for v in values if pd.notna(v)})
    except (AttributeError, KeyError, ValueError, IndexError, StopIteration, TypeError):
        return []


def make_input(tanggal, airline, origin, destination, departure, arrival, duration, distance):
    # Exactly the same eleven features created in the original notebook.
    return pd.DataFrame([{
        "MONTH": tanggal.month, "DAY": tanggal.day, "DAY_OF_WEEK": tanggal.isoweekday(),
        "AIRLINE": airline, "ORIGIN_AIRPORT": origin, "DESTINATION_AIRPORT": destination,
        "SCHEDULED_TIME": duration, "DISTANCE": distance,
        "SCHEDULED_DEP_HOUR": departure.hour, "SCHEDULED_DEP_MINUTE": departure.minute,
        "SCHEDULED_ARR_HOUR": arrival.hour,
    }], columns=FEATURES)


def predict(model, frame):
    label = int(model.predict(frame)[0])
    classes = list(model.classes_)
    score = float(model.predict_proba(frame)[0, classes.index(1)])
    if label not in (0, 1) or not 0 <= score <= 1:
        raise ValueError("Output model tidak sesuai dengan klasifikasi biner.")
    return label, score


def show_prediction(name, label, score):
    color = "#ffd69a" if label else "#c5fa76"
    status = "Diprediksi terlambat" if label else "Diprediksi tidak terlambat"
    detail = "Lebih dari 15 menit" if label else "Maksimal 15 menit"
    html(
        f'<div class="result-card"><div style="color:#aab7cb;font-size:.83rem">{escape(name)}</div>'
        f'<h3 style="color:{color}">{status}</h3><div style="color:#b5c3d6">{detail}</div>'
        f'<div class="score">{fmt_score(score)}</div>'
        '<div class="bar-label"><span>Skor model untuk kelas terlambat</span></div>'
        f'<div class="bar-track"><div class="bar-fill" style="background:{color};'
        f'width:{score*100:.2f}%"></div></div>'
        '<div class="result-note">Skor model belum dikalibrasi sebagai peluang kejadian nyata.</div></div>'
    )


def model_error(name, exc):
    st.error(f"{name} gagal dimuat atau digunakan: {exc}")
    st.caption(f"Pastikan file model asli ada di {OUTPUT.name}/ dan versi Python, scikit-learn, "
               "XGBoost, NumPy serta joblib sesuai dengan environment training. "
               "Di macOS, XGBoost juga memerlukan runtime OpenMP (libomp).")


def choose_category(label, values, preferred, key, format_func=str):
    if values:
        return st.selectbox(label, values, index=values.index(preferred) if preferred in values else 0,
                            format_func=format_func, key=key)
    return st.text_input(label, preferred, key=key).strip().upper()


# Top navigation — native Streamlit widgets, so every navigation item works.
html('<div class="brand"><div class="brand-mark" aria-hidden="true">✈</div>'
     '<div><div class="brand-name">AeroPredict<span style="color:#c5fa76">.</span></div>'
     '<div class="brand-sub">FLIGHT DELAY PREDICTION</div></div></div>')
page = st.radio("Navigasi", ["Beranda", "Prediksi", "Evaluasi Model", "Tentang"],
                horizontal=True, key="navigation", label_visibility="collapsed")

evaluation, eval_error = get_evaluation()
comparison, comp_error = optional_artifact("hasil_perbandingan_tuning.csv", read_comparison)
selection, selection_error = optional_artifact("pemilihan_model_cv.csv", read_selection)
training_info, info_error = optional_artifact("informasi_training.json", read_training_info)

if page == "Beranda":
    if evaluation is not None:
        best_name = evaluation["F1-Score"].idxmax()
        best_f1 = fmt_score(evaluation.loc[best_name, "F1-Score"])
        mini = '<div class="comparison-mini"><div class="board-desc">F1-score pada data uji</div>' + "".join(
            bar(display_variant(name, selection), float(evaluation.loc[name, "F1-Score"]), COLORS[name]) for name in MODELS
        ) + "</div>"
        metric_value = best_f1
        metric_note = best_name + " · F1-score tertinggi"
    else:
        mini = '<div class="comparison-mini board-desc">Metrik akan tampil setelah file evaluasi tersedia.</div>'
        metric_value = "—"
        metric_note = "Menunggu file evaluasi"
    html(
        '<div class="hero"><div><div class="kicker">Machine learning untuk transportasi udara</div>'
        '<h1>Prediksi delay,<br>sebelum <em>lepas landas.</em></h1>'
        '<p>Bandingkan Random Forest dan XGBoost untuk mengenali potensi '
        'keterlambatan keberangkatan pesawat berdasarkan jadwal, rute dan maskapai.</p></div>'
        '<div class="board"><div class="board-header"><span class="board-title">Flight overview</span>'
        '<span class="live-label">Contoh rute</span></div>'
        '<div class="route"><div><div class="airport-code">JFK</div><div class="airport-caption">New York</div></div>'
        '<div class="runway"><span class="plane-symbol" aria-hidden="true">✈</span></div>'
        '<div style="text-align:right"><div class="airport-code">LAX</div><div class="airport-caption">Los Angeles</div></div></div>'
        '<div class="board-desc">Klasifikasi: keterlambatan &gt; 15 menit atau maksimal 15 menit.</div>'
        + mini + '</div></div>'
    )
    c1, c2 = st.columns([1, 1])
    with c1:
        st.button("Mulai prediksi →", type="primary", width="stretch",
                  on_click=jump, args=("Prediksi",))
    with c2:
        st.button("Lihat hasil evaluasi", width="stretch",
                  on_click=jump, args=("Evaluasi Model",))
    html('<div class="stat-grid">' +
         stat("Model pembelajaran mesin", "2", "Random Forest & XGBoost") +
         stat("Fitur untuk prediksi", "11", "Jadwal, maskapai & rute") +
         stat("F1-score terbaik", metric_value, metric_note) + "</div>")
    st.subheader("Dua algoritma, satu tujuan")
    html('<div class="card-grid"><div class="info-card"><h3><span style="color:#8fa7ff">●</span> Random Forest</h3>'
         '<p>Menggabungkan prediksi banyak decision tree untuk mengurangi varians dan menangkap pola nonlinier.</p></div>'
         '<div class="info-card"><h3><span style="color:#c5fa76">●</span> XGBoost</h3>'
         '<p>Membangun pohon secara bertahap untuk memperbaiki kesalahan model sebelumnya.</p></div></div>')
    st.caption("Data historis US DOT tahun 2015. Aplikasi ini merupakan proyek akademik, bukan pelacak penerbangan real-time.")

elif page == "Prediksi":
    section("Prediksi penerbangan", "Isi jadwal dan rute. Pilih satu model atau bandingkan keduanya pada input yang sama.")
    mode = st.selectbox("Algoritma", ["Bandingkan keduanya", *MODELS], key="algorithm")
    chosen = list(MODELS) if mode == "Bandingkan keduanya" else [mode]
    loaded = {}
    for name in chosen:
        path = locate(MODELS[name])
        if not path.is_file():
            st.error(f"File {MODELS[name]} tidak ditemukan. Simpan di folder {OUTPUT.name}/.")
        else:
            try:
                loaded[name] = load_model(str(path), path.stat().st_mtime_ns)
            except Exception as exc:
                model_error(name, exc)

    if loaded:
        sample_model = next(iter(loaded.values()))
        def common_categories(feature):
            lists = [categories(m, feature) for m in loaded.values()]
            # The notebook uses identical preprocessing; restrict both to common codes.
            if all(lists):
                return sorted(set(lists[0]).intersection(*map(set, lists[1:])))
            return categories(sample_model, feature)

        airline_options = common_categories("AIRLINE")
        origins = common_categories("ORIGIN_AIRPORT")
        destinations = common_categories("DESTINATION_AIRPORT")
        # Use explicit keys per model selection to avoid retaining incompatible codes.
        keybase = mode.replace(" ", "_")
        with st.form("flight_form_" + keybase):
            st.markdown("### Informasi jadwal & rute")
            left, right = st.columns(2)
            with left:
                tanggal = st.date_input("Tanggal keberangkatan", value=date(2015, 6, 15),
                                        min_value=date(1900, 1, 1), max_value=date(2100, 12, 31),
                                        key="date_" + keybase)
                airline = choose_category("Maskapai", airline_options or sorted(AIRLINES),
                                          "AA", "airline_" + keybase,
                                          lambda x: f"{x} — {AIRLINES.get(x, x)}")
                origin = choose_category("Bandara asal", origins, "JFK", "origin_" + keybase)
                departure = st.time_input("Jam keberangkatan (waktu lokal)", value=time(8, 30),
                                          key="dep_" + keybase)
            with right:
                destination = choose_category("Bandara tujuan", destinations, "LAX", "dest_" + keybase)
                arrival = st.time_input("Jam kedatangan (waktu lokal)", value=time(11),
                                        key="arr_" + keybase)
                duration = st.number_input("Durasi terjadwal (menit)", min_value=1, max_value=1440,
                                           value=360, step=1, key="duration_" + keybase)
                distance = st.number_input("Jarak (mil)", min_value=1, max_value=20000,
                                           value=2475, step=1, key="distance_" + keybase)
            st.caption("Gunakan kode maskapai/bandara dan jadwal sebelum berangkat. Durasi bukan selisih jam lokal antarzona waktu.")
            submit = st.form_submit_button("Jalankan prediksi →", type="primary", width="stretch")

        if submit:
            if not airline or not origin or not destination or origin == destination:
                st.error("Isi maskapai serta dua kode bandara yang berbeda.")
            elif len(loaded) != len(chosen):
                st.error("Salah satu model belum tersedia. Pilih model yang berhasil dimuat atau perbaiki file model.")
            else:
                frame = make_input(tanggal, airline, origin, destination, departure, arrival, duration, distance)
                if tanggal.year != 2015:
                    st.warning("Tahun di luar data historis 2015. Interpretasikan hasil sebagai demonstrasi, bukan perkiraan kondisi saat ini.")
                for name, model in loaded.items():
                    for feature, value in [("AIRLINE", airline), ("ORIGIN_AIRPORT", origin),
                                           ("DESTINATION_AIRPORT", destination)]:
                        accepted = categories(model, feature)
                        if accepted and value not in accepted:
                            st.warning(f"{name}: {feature} {value} tidak ditemukan pada kategori training.")
                st.subheader(f"Hasil prediksi · {origin} → {destination}")
                panels = st.columns(len(loaded))
                summary = []
                for column, (name, model) in zip(panels, loaded.items()):
                    with column:
                        try:
                            label, score = predict(model, frame)
                            show_prediction(display_variant(name, selection), label, score)
                            summary.append((name, label, score))
                        except Exception as exc:
                            model_error(name, exc)
                if len(summary) == 2:
                    if summary[0][1] == summary[1][1]:
                        st.info("Kedua model menghasilkan kelas prediksi yang sama untuk input ini.")
                    else:
                        st.warning("Kedua model berbeda prediksi. Periksa metrik evaluasi dan keterbatasan masing-masing model.")
                with st.expander("Lihat 11 fitur yang dikirim ke model"):
                    st.dataframe(frame, width="stretch", hide_index=True)
    else:
        st.info("Periksa file model terlebih dahulu. Halaman evaluasi dan tentang tetap dapat dibuka.")
    st.caption("Prediksi tidak menjamin kondisi penerbangan aktual. Target mengikuti notebook: DEPARTURE_DELAY > 15 menit.")

elif page == "Evaluasi Model":
    section("Evaluasi model", "Bandingkan model terpilih, dampak tuning, dan hasil validasi silang.")
    st.caption(f"Sumber hasil: {OUTPUT.name}/")
    show_tuning(comparison, comp_error, selection, selection_error, evaluation)
    st.divider()
    st.subheader("Performa model terpilih pada data uji")
    if evaluation is None:
        st.warning(eval_error)
    else:
        ties = evaluation["F1-Score"].eq(evaluation["F1-Score"].max())
        best = evaluation["F1-Score"].idxmax()
        winner = "Seri" if ties.sum() > 1 else best
        acc = evaluation["Accuracy"].max()
        html('<div class="stat-grid">' + stat("F1-score terbaik", fmt_score(evaluation["F1-Score"].max()), winner) +
             stat("Accuracy tertinggi", fmt_score(acc), "Pada data uji") +
             stat("Metrik dibandingkan", str(len(METRICS)), "Masing-masing bernilai 0–1") + '</div>')
        html('<div class="legend">' + "".join(
            f'<span style="--swatch:{COLORS[name]}">{escape(name)}</span>' for name in MODELS) + "</div>")
        explanations = {
            "Accuracy": "Proporsi keseluruhan prediksi yang benar.",
            "Precision": "Proporsi prediksi terlambat yang benar-benar terlambat.",
            "Recall": "Proporsi penerbangan terlambat yang berhasil dikenali.",
            "F1-Score": "Rata-rata harmonis precision dan recall.",
            "ROC-AUC": "Kemampuan membedakan kelas di berbagai ambang skor.",
        }
        metric_cards = []
        for metric in METRICS:
            metric_cards.append('<div class="metric-panel"><h3>' + escape(metric) + '</h3><p>' +
                                escape(explanations[metric]) + '</p>' + "".join(
                                 bar(name, float(evaluation.loc[name, metric]), COLORS[name]) for name in MODELS
                                ) + '</div>')
        html('<div class="card-grid">' + "".join(metric_cards) + '</div>')
        st.subheader("Tabel hasil evaluasi")
        headers = "<th>Model</th>" + "".join(f"<th>{escape(m)}</th>" for m in METRICS)
        rows = []
        for name in MODELS:
            vals = "".join(
                f'<td class="{"best-cell" if evaluation.loc[name, m] == evaluation[m].max() else ""}">'
                f'{evaluation.loc[name, m]:.4f}</td>' for m in METRICS)
            rows.append(f"<tr><td>{escape(display_variant(name, selection))}</td>{vals}</tr>")
        html('<div class="table-wrap"><table class="metrics-table"><thead><tr>' + headers +
             '</tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>')
        st.download_button("Unduh hasil evaluasi CSV", evaluation.to_csv().encode("utf-8"),
                           file_name="hasil_evaluasi_model.csv", mime="text/csv")
        st.subheader("Analisis hasil")
        other = next(x for x in MODELS if x != best)
        gap = float(evaluation.loc[best, "F1-Score"] - evaluation.loc[other, "F1-Score"]) * 100
        if ties.sum() > 1:
            st.write("Kedua model mempunyai F1-score yang sama pada hasil evaluasi ini. "
                     "Bandingkan recall, precision dan ROC-AUC sebelum memilih model.")
        else:
            st.write(f"**{best}** memiliki F1-score tertinggi ({fmt_score(evaluation.loc[best, 'F1-Score'])}), "
                     f"unggul {gap:.2f} poin persentase dari {other}. "
                     "F1-score diprioritaskan karena kelas keterlambatan tidak selalu seimbang.")
        recall_winner = evaluation["Recall"].idxmax()
        precision_winner = evaluation["Precision"].idxmax()
        if evaluation["Recall"].nunique() == 1:
            st.write("Recall kedua model sama.")
        else:
            st.write(f"Recall tertinggi: **{recall_winner}** ({fmt_score(evaluation.loc[recall_winner, 'Recall'])}). "
                     "Recall yang lebih tinggi berarti lebih banyak kasus terlambat terdeteksi.")
        if evaluation["Precision"].nunique() == 1:
            st.write("Precision kedua model sama.")
        else:
            st.write(f"Precision tertinggi: **{precision_winner}** ({fmt_score(evaluation.loc[precision_winner, 'Precision'])}). "
                     "Precision yang lebih tinggi berarti lebih sedikit kesalahan di antara prediksi terlambat.")
        st.caption("Analisis dihitung dari CSV yang disimpan notebook, bukan hasil pengukuran real-time. "
                   "Perbandingan pada data uji belum membuktikan generalisasi ke tahun lain.")

    st.divider()
    st.subheader("Visualisasi eksperimen")
    graph("perbandingan_tuning.png", "Grafik sebelum dan sesudah tuning")
    graph("roc_curve.png", "ROC Curve — model terpilih")
    graph("confusion_matrix.png", "Confusion matrix kedua model")
    a, b = st.columns(2)
    with a:
        graph("distribusi_keterlambatan.png", "Distribusi kelas")
    with b:
        graph("perbandingan_model.png", "Grafik evaluasi dari notebook")

else:
    section("Tentang proyek", "Proyek Ujian Akhir Pembelajaran Mesin · topik transportasi udara.")
    st.markdown("### Judul penelitian")
    st.write("Perbandingan Algoritma Random Forest dan XGBoost untuk Prediksi Keterlambatan "
             "Keberangkatan Pesawat Menggunakan Data Tabular.")
    st.markdown("### Ringkasan dataset terbaru")
    if training_info is not None:
        info = training_info
        html('<div class="stat-grid">' +
             stat("Baris data awal", format_count(info.get("raw_rows")), "Jumlah baris CSV asli") +
             stat("Kolom data awal", format_count(info.get("raw_columns")), "Kolom sebelum preprocessing") +
             stat("Data valid", format_count(info.get("eligible_rows")), "Setelah pembersihan target/pembatalan") +
             stat("Data eksperimen", format_count(info.get("experiment_rows")), "Data yang digunakan") +
             stat("Data latih", format_count(info.get("train_rows")), "Training + cross-validation") +
             stat("Data uji", format_count(info.get("test_rows")), "Evaluasi model") + "</div>")
        st.caption("Angka ditampilkan dari informasi_training.json, bukan data eksperimen lama.")
    else:
        st.info(info_error)
    st.markdown("### Dataset & metode")
    st.markdown(f"- [US DOT Flight Delays and Cancellations 2015 — Kaggle]({DATASET_URL})\n"
                "- Target biner: 1 jika DEPARTURE_DELAY > 15 menit, dan 0 jika maksimal 15 menit.\n"
                "- Penerbangan batal dan target kosong dikeluarkan.\n"
                "- One-hot encoding pada fitur kategorikal; imputasi median/modus.\n"
                "- Pembagian data latih dan uji dengan stratifikasi.\n"
                "- Tuning hyperparameter pada data latih menggunakan RandomizedSearchCV.\n"
                "- Fitur aktual setelah keberangkatan tidak digunakan sebagai input untuk mencegah data leakage.")
    st.markdown("### Konfigurasi eksperimen")
    if training_info is not None:
        info = training_info
        features = info.get("features", [])
        feature_count = len(features) if isinstance(features, list) else None
        html('<div class="stat-grid">' +
             stat("Fitur model", format_count(feature_count), "Input jadwal, maskapai, rute") +
             stat("Fold CV", format_count(info.get("cv_folds")), "Stratified cross-validation") +
             stat("Kombinasi tuning", format_count(info.get("tuning_iterations")), "Per algoritma") + "</div>")
        st.write("Metrik pemilihan:", str(info.get("primary_metric", "Belum diketahui")))
        params = info.get("best_tuned_params", {})
        variants = info.get("selected_variants", {})
        if not isinstance(params, dict):
            params = {}
        if not isinstance(variants, dict):
            variants = {}
        cols = st.columns(2)
        for column, name in zip(cols, MODELS):
            with column:
                st.markdown(f"#### {name}")
                variant = selection.loc[name, "Varian terpilih"] if selection is not None else variants.get(name, "Belum diketahui")
                st.write("Varian yang digunakan:", str(variant))
                values = params.get(name, {})
                if isinstance(values, dict) and values:
                    title = "Hyperparameter hasil tuning terpilih" if variant == "Tuned" else "Kandidat tuning terbaik (bukan model baseline yang dipakai)"
                    st.caption(title)
                    param_table = pd.DataFrame([{
                        "Hyperparameter": str(k).removeprefix("model__"), "Nilai": str(v)
                    } for k, v in values.items()])
                    st.dataframe(param_table, hide_index=True, width="stretch")
                else:
                    st.caption("Informasi hyperparameter tuning belum tersedia.")
        with st.expander("Lihat versi library training"):
            installed = info.get("installed_versions", {})
            if isinstance(installed, dict) and installed:
                st.dataframe(pd.DataFrame([{"Library": str(k), "Versi": str(v)} for k, v in installed.items()]),
                             hide_index=True, width="stretch")
            else:
                st.caption("Versi library belum tersedia.")
    else:
        st.caption("Tambahkan informasi_training.json untuk menampilkan konfigurasi aktual.")
    st.markdown("### Keterbatasan")
    st.write("Model belajar dari data historis 2015. Kondisi cuaca saat ini, gangguan operasional real-time, "
             "dan penerbangan batal tidak diprediksi. Untuk penelitian lanjutan, uji pemisahan berdasarkan waktu "
             "dan lakukan tuning pada data validasi, bukan data uji.")
    st.markdown("### Status file proyek")
    for file in [*MODELS.values(), "hasil_evaluasi_model.csv", "confusion_matrix.png",
                 "perbandingan_model.png", "distribusi_keterlambatan.png",
                 "hasil_perbandingan_tuning.csv", "pemilihan_model_cv.csv", "informasi_training.json",
                 "perbandingan_tuning.png", "roc_curve.png", "requirements_model.txt"]:
        found = locate(file).is_file()
        col = "status-ok" if found else "status-warn"
        word = "Tersedia" if found else "Belum tersedia"
        html(f'<div style="display:flex;justify-content:space-between;gap:10px;padding:9px 0;border-bottom:1px solid #26354a">'
             f'<span style="overflow-wrap:anywhere">{escape(file)}</span><strong class="{col}">{word}</strong></div>')
    st.caption("File tersedia tidak berarti model telah berhasil dimuat; uji melalui halaman Prediksi.")

st.divider()
html('<div class="footer">AeroPredict · Proyek Pembelajaran Mesin<br>'
     'Random Forest &amp; XGBoost · Data historis, bukan layanan informasi penerbangan.</div>')
