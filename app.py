from __future__ import annotations

from io import StringIO
from pathlib import Path
import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from utils.model import (
    build_feature_frame,
    get_categorical_options,
    get_default_value,
    get_model_features,
    get_model_numeric_features,
    infer_feature_kind,
    load_kpis,
    load_model,
    load_reference_data,
    predict_churn_probability,
)


st.set_page_config(
    page_title="Plateforme de Suivi du Churn Client",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

    .stApp {
        background: radial-gradient(1200px 600px at 0% 0%, #eaf5f1 0%, #f7fbfa 45%, #ffffff 100%);
    }

    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif;
        letter-spacing: -0.01em;
        color: #11332b;
    }

    [data-testid="stMarkdownContainer"], p, li, label {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    .hero {
        border: 1px solid #c8ded7;
        background: linear-gradient(135deg, #0f5c4b 0%, #2d8c75 65%, #74b8a8 100%);
        color: #f5fffb;
        border-radius: 18px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
        box-shadow: 0 8px 28px rgba(11, 49, 40, 0.18);
    }

    .hero p {
        color: #e8fff7;
        margin: 0;
    }

    .panel {
        border: 1px solid #dcebe6;
        border-radius: 16px;
        background: rgba(255, 255, 255, 0.82);
        padding: 0.8rem 1rem;
        box-shadow: 0 6px 16px rgba(17, 51, 43, 0.06);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1 style="margin:0;">Plateforme de Suivi du Churn Client</h1>
            <p>Identifiez les clients à risque, suivez les indicateurs clés et facilitez la prise de décision.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

POWER_BI_EMBED_URL = (
    "https://app.powerbi.com/reportEmbed?"
    "reportId=399addcb-697b-4f0d-9251-ed2fa6073244"
    "&autoAuth=true"
    "&ctid=604f1a96-cbe8-43f8-abbf-f8eaf5d85730"
)
COMPARISON_MD_PATH = Path(__file__).resolve().parents[1] / "04_machine_learning" / "comparison.md"


def build_power_bi_embed_url(
    base_url: str,
    show_filters: bool,
    show_navigation: bool,
) -> str:
    parsed = urlparse(base_url)
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query["filterPaneEnabled"] = "true" if show_filters else "false"
    query["navContentPaneEnabled"] = "true" if show_navigation else "false"
    updated_query = urlencode(query, doseq=True)
    return urlunparse(parsed._replace(query=updated_query))


@st.cache_data
def load_model_comparison() -> pd.DataFrame:
    if not COMPARISON_MD_PATH.exists():
        return pd.DataFrame()

    content = COMPARISON_MD_PATH.read_text(encoding="utf-8")
    table_lines: list[str] = []
    in_table = False

    for line in content.splitlines():
        if line.strip().startswith("| Modele"):
            in_table = True
            table_lines.append(line)
            continue
        if in_table and line.strip().startswith("|---"):
            continue
        if in_table and line.strip().startswith("|"):
            table_lines.append(line)
            continue
        if in_table:
            break

    if not table_lines:
        return pd.DataFrame()

    cleaned = "\n".join(line.strip().strip("|") for line in table_lines)
    df = pd.read_csv(StringIO(cleaned), sep="\\|", engine="python")
    df.columns = [col.strip() for col in df.columns]

    metric_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
    for col in metric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "PR-AUC" in df.columns:
        df = df.sort_values("PR-AUC", ascending=False, na_position="last").reset_index(drop=True)

    df.insert(0, "Rang", range(1, len(df) + 1))
    return df


@st.cache_data
def get_retained_model_name() -> str:
    if not COMPARISON_MD_PATH.exists():
        return ""

    content = COMPARISON_MD_PATH.read_text(encoding="utf-8")
    match = re.search(r"Modele final:\s*\*\*(.+?)\*\*", content)
    if not match:
        return ""
    return match.group(1).strip()


def style_model_comparison(df: pd.DataFrame, retained_model: str):
    retained_norm = retained_model.strip().lower()

    def _row_style(row: pd.Series) -> list[str]:
        row_model = str(row.get("Modele", "")).strip().lower()
        if row_model == retained_norm and retained_norm:
            return [
                "background-color: #e8f7ee; color: #0f5132; font-weight: 700; border-left: 4px solid #198754"
            ] * len(row)
        return ["background-color: #fdeaea; color: #842029"] * len(row)

    metric_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
    formatters = {col: "{:.4f}" for col in metric_cols if col in df.columns}
    return df.style.apply(_row_style, axis=1).format(formatters)


def _first_non_null(series: pd.Series) -> object:
    valid = series.dropna()
    if valid.empty:
        return None
    return valid.iloc[0]


def _mode_or_first(series: pd.Series) -> object:
    valid = series.dropna()
    if valid.empty:
        return None
    mode = valid.mode(dropna=True)
    if not mode.empty:
        return mode.iloc[0]
    return valid.iloc[0]


def _years_from_date(value: object) -> float | None:
    parsed = pd.to_datetime(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(parsed):
        return None
    return float((pd.Timestamp.today() - parsed).days / 365.25)


def build_customer_input(
    customer_df: pd.DataFrame,
    model_features: list[str],
    defaults: dict[str, object],
    kinds: dict[str, str],
) -> dict[str, object]:
    model_input = defaults.copy()

    for feature in model_features:
        if feature not in customer_df.columns:
            continue

        series = customer_df[feature]
        kind = kinds.get(feature, "categorical")
        if kind == "numeric":
            numeric_series = pd.to_numeric(series, errors="coerce").dropna()
            if not numeric_series.empty:
                model_input[feature] = float(numeric_series.median())
        elif kind == "date":
            first_date = _first_non_null(series)
            if first_date is not None:
                model_input[feature] = str(first_date)
        else:
            value = _mode_or_first(series)
            if value is not None:
                model_input[feature] = str(value)

    if "NB_ACCOUNTS_PER_CUSTOMER" in model_features:
        if "ACCOUNT_NO" in customer_df.columns:
            model_input["NB_ACCOUNTS_PER_CUSTOMER"] = float(customer_df["ACCOUNT_NO"].nunique())
        else:
            model_input["NB_ACCOUNTS_PER_CUSTOMER"] = float(len(customer_df))

    if "AGE" in model_features and "DATE_OF_BIRTH" in customer_df.columns:
        dob = _first_non_null(customer_df["DATE_OF_BIRTH"])
        age_years = _years_from_date(dob)
        if age_years is not None:
            model_input["AGE"] = age_years

    if "CUSTOMER_SENIORITY_YEARS" in model_features and "CUST_OPENING_DATE" in customer_df.columns:
        opened = _first_non_null(customer_df["CUST_OPENING_DATE"])
        seniority = _years_from_date(opened)
        if seniority is not None:
            model_input["CUSTOMER_SENIORITY_YEARS"] = seniority

    if "ACCOUNT_SENIORITY_YEARS" in model_features and "ACCT_OPENING_DATE" in customer_df.columns:
        parsed = pd.to_datetime(customer_df["ACCT_OPENING_DATE"], errors="coerce").dropna()
        if not parsed.empty:
            ages = (pd.Timestamp.today() - parsed).dt.days / 365.25
            model_input["ACCOUNT_SENIORITY_YEARS"] = float(ages.median())

    return model_input


try:
    model = load_model()
except Exception as exc:
    st.error(f"Impossible de charger le modele: {exc}")
    st.stop()

reference_df = load_reference_data()
kpis = load_kpis()
model_features = get_model_features(model)
model_numeric_features = get_model_numeric_features(model)


tab_bi, tab_predict, tab_risk = st.tabs([
    "Vue BI",
    "Prediction individuelle",
    "Clients a risque",
])

with tab_bi:
    st.subheader("Matrice de comparaison entre 6 modèles")
    comparison_df = load_model_comparison()
    retained_model = get_retained_model_name()

    if comparison_df.empty:
        st.info("Le fichier de comparaison des modèles est indisponible.")
    else:
        cols = ["Rang", "Modele", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
        available_cols = [c for c in cols if c in comparison_df.columns]

        info_left, info_right = st.columns(2)
        info_left.metric("Modèle retenu", retained_model if retained_model else "Non défini")
        info_right.metric("Modèles non retenus", max(len(comparison_df) - 1, 0))

    
        styled_df = style_model_comparison(comparison_df[available_cols], retained_model)
        st.dataframe(styled_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Dashboard Power BI")
    st.caption("Visualisation BI embarquée depuis Power BI avec commandes IHM.")

    if "bi_show_filters" not in st.session_state:
        st.session_state["bi_show_filters"] = True
    if "bi_show_navigation" not in st.session_state:
        st.session_state["bi_show_navigation"] = True
    if "bi_compact_view" not in st.session_state:
        st.session_state["bi_compact_view"] = False

    controls_left, controls_mid, controls_right, controls_ext = st.columns([1, 1, 1, 1.3])

    filters_icon = "🎛️ Masquer filtres" if st.session_state["bi_show_filters"] else "🎛️ Afficher filtres"
    if controls_left.button(filters_icon, use_container_width=True, help="Afficher ou masquer le volet de filtres Power BI"):
        st.session_state["bi_show_filters"] = not st.session_state["bi_show_filters"]

    nav_icon = "🧭 Masquer navigation" if st.session_state["bi_show_navigation"] else "🧭 Afficher navigation"
    if controls_mid.button(nav_icon, use_container_width=True, help="Afficher ou masquer la navigation des pages du rapport"):
        st.session_state["bi_show_navigation"] = not st.session_state["bi_show_navigation"]

    size_icon = "🖼️ Vue compacte" if not st.session_state["bi_compact_view"] else "🖥️ Vue large"
    if controls_right.button(size_icon, use_container_width=True, help="Changer la taille d'affichage du dashboard"):
        st.session_state["bi_compact_view"] = not st.session_state["bi_compact_view"]

    controls_ext.link_button(
        "↗ Ouvrir Power BI",
        url=POWER_BI_EMBED_URL,
        use_container_width=True,
        help="Ouvrir le dashboard dans un nouvel onglet",
    )

    dynamic_embed_url = build_power_bi_embed_url(
        POWER_BI_EMBED_URL,
        show_filters=st.session_state["bi_show_filters"],
        show_navigation=st.session_state["bi_show_navigation"],
    )

    iframe_width = "100%"
    iframe_height = "500" if st.session_state["bi_compact_view"] else "680"
    component_height = 520 if st.session_state["bi_compact_view"] else 700

    iframe_html = f"""
    <iframe
        title=\"PI\"
        width=\"{iframe_width}\"
        height=\"{iframe_height}\"
        src=\"{dynamic_embed_url}\"
        frameborder=\"0\"
        allowFullScreen=\"true\">
    </iframe>
    """
    components.html(iframe_html, height=component_height, scrolling=False)

    st.markdown(f"Lien direct: [Ouvrir le rapport Power BI]({dynamic_embed_url})")

with tab_predict:
    st.subheader("Prédiction individuelle du risque de churn")
    st.caption("Saisissez uniquement le CUSTOMER_NO. Le profil client est reconstruit automatiquement avant la prédiction.")

    defaults: dict[str, object] = {}
    kinds: dict[str, str] = {}
    for feature in model_features:
        inferred = infer_feature_kind(feature, reference_df)
        if feature in model_numeric_features and inferred != "date":
            kind = "numeric"
        else:
            kind = inferred
        kinds[feature] = kind
        defaults[feature] = get_default_value(feature, kind, reference_df)

    with st.form("prediction_form"):
        customer_no_input = st.text_input("CUSTOMER_NO", placeholder="Ex: C318650")

        submitted = st.form_submit_button("Prédire le churn")

    if submitted:
        customer_no = customer_no_input.strip().upper()
        if not customer_no:
            st.warning("Veuillez saisir un CUSTOMER_NO.")
        elif "CUSTOMER_NO" not in reference_df.columns:
            st.error("La colonne CUSTOMER_NO est absente de la source de référence.")
        else:
            customer_rows = reference_df[
                reference_df["CUSTOMER_NO"].astype(str).str.upper().eq(customer_no)
            ].copy()

            if customer_rows.empty:
                st.warning(f"Aucun client trouvé pour CUSTOMER_NO = {customer_no}.")
            else:
                model_input = build_customer_input(customer_rows, model_features, defaults, kinds)
                input_df = build_feature_frame(model_input, model_features)
                proba = predict_churn_probability(model, input_df)
                risk = "Risque élevé" if proba >= 0.5 else "Risque modéré"

                r1, r2, r3 = st.columns(3)
                r1.metric("CUSTOMER_NO", customer_no)
                r2.metric("Probabilité de churn", f"{proba * 100:.2f}%")
                r3.metric("Statut", risk)

                st.progress(min(max(proba, 0.0), 1.0), text="Niveau de risque estimé")

                profile_cols = [
                    "CUSTOMER_NO",
                    "NATURE_CLIENT",
                    "PARTYCLASS",
                    "MARITAL_STATUS",
                    "CURRENCY",
                    "PRODUCT_LINE",
                    "BRANCH",
                ]
                shown_profile_cols = [c for c in profile_cols if c in customer_rows.columns]
                if shown_profile_cols:
                    st.markdown("### Profil client trouvé")
                    st.dataframe(customer_rows[shown_profile_cols].drop_duplicates().head(1), use_container_width=True)

                st.markdown("### Comptes trouvés pour ce client")
                st.dataframe(customer_rows.head(50), use_container_width=True)

with tab_risk:
    st.subheader("Clients actifs à risque élevé")
    risk_df = kpis.get("KPI10_clients_actifs_a_risque", pd.DataFrame())

    if risk_df.empty:
        st.warning("Le fichier KPI10 est indisponible. Lancez le module BI pour le générer.")
    else:
        st.caption("Source: KPI10_clients_actifs_a_risque.csv")

        cols_to_show = [
            "CUSTOMER_NO",
            "segment",
            "anciennete_annees",
            "nb_comptes",
            "solde",
            "agence",
        ]
        available = [c for c in cols_to_show if c in risk_df.columns]

        top_n = st.slider("Nombre de clients à afficher", min_value=10, max_value=200, value=50, step=10)
        shown = risk_df[available].head(top_n).copy()
        st.dataframe(shown, use_container_width=True)

        csv_data = shown.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Télécharger la liste affichée (CSV)",
            data=csv_data,
            file_name="clients_actifs_a_risque.csv",
            mime="text/csv",
        )

st.caption("Application Streamlit pour : ML + BI + déploiement cloud.")
