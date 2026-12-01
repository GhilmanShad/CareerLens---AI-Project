import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import os
import html
from pathlib import Path

# Modules Imports
from modules.data_loader import load_and_inspect_data, prepare_dataset
from modules.preprocessing import clean_data
from modules.outlier_detection import detect_zscore_outliers, detect_iqr_outliers
from modules.knn import get_knn_recommendations, predict_job_level, recommend_live_jobs
from modules.kmeans import run_kmeans  
from modules.decision_tree import build_tree, predict
from modules.decision_tree_features import extract_features
from modules.experience_classifier import load_model, predict_level
from modules.model_evaluation import render_model_evaluation


from modules.graph_search import bfs, dfs, a_star, CAREER_GRAPH, calculate_path_cost
from modules.job_fetcher import fetch_arbeitnow_jobs, JobFetchError
from modules.live_preprocessing import normalize_live_jobs, split_pipe_values
from modules.live_storage import (
    add_application,
    load_live_jobs,
    load_applications,
    get_live_jobs_status,
    record_refresh_error,
    upsert_live_jobs,
    update_application_status,
)
from modules.career_insights import (
    DEFAULT_AGING_DAYS,
    DEFAULT_FRESH_DAYS,
    DEFAULT_MIN_SKILL_POSTINGS,
    DEFAULT_TREND_CHANGE_PCT,
    EXPERIENCE_LEVEL_PATTERNS,
    analyze_skill_trends,
    evaluate_jobs_freshness,
    skill_demand,
    skill_gap,
)
from modules.resume_tools import (
    CAREER_TOOLS_LIVE_COLUMNS,
    CORE_ROLES,
    ROLE_CATEGORIES,
    build_learning_roadmap,
    compare_career_roles,
    demand_summary,
    extract_resume_text,
    forecast_demand,
    matching_jobs,
    resume_skills,
)


def calculate_skill_demand(descriptions):
    skills = [
        'Python', 'SQL', 'Excel',
        'Pandas', 'Machine Learning', 'Statistics'
    ]

    counts = []
    valid = descriptions.dropna()
    for skill in skills:
        counts.append(
            int(valid.str.contains(
                rf'\b{skill}\b',
                case=False,
                regex=True,
                na=False
            ).sum())
        )

    total = len(descriptions)

    demands = [
        round(count / total * 100, 1) if total else 0
        for count in counts
    ]

    top_skill = (
        skills[counts.index(max(counts))]
        if any(counts) else "N/A"
    )

    return skills, demands, top_skill

# Page configuration
st.set_page_config(page_title="CareerLens", page_icon="📊", layout="wide")

@st.cache_resource
def get_experience_model():
    return load_model()


# --- PROFESSIONAL THEME (prototype: dark emerald sidebar + light workspace) ---
_THEME_PATH = Path(__file__).resolve().parent / "assets" / "theme.css"
st.markdown(
    f"<style>{_THEME_PATH.read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)

# Palette shared by every Matplotlib figure so charts match the UI.
EMERALD = "#10B981"
EMERALD_DARK = "#047857"
DEEP_GREEN = "#04261E"
AMBER = "#F59E0B"
ROSE = "#F43F5E"
SLATE = "#64748B"
GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": ["Inter", "Segoe UI", "Arial", "sans-serif"],
    "axes.edgecolor": GRID,
    "axes.labelcolor": SLATE,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "text.color": "#0F172A",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PAGE_META = {
    "Market Overview": (
        "Market Overview",
        "Dataset summary, skill demand, and top job titles.",
    ),
    "Salary & Outliers": (
        "Salary & Outliers",
        "Compare Z-score and IQR outlier detection side by side.",
    ),
    "KNN Recommendations": (
        "KNN Recommendations",
        "Find job postings whose salaries sit closest to your target.",
    ),
    "K-Means Clustering": (
        "K-Means Clustering",
        "Group postings by salary similarity and inspect cluster centroids.",
    ),
    "Decision Tree": (
        "Decision Tree",
        "Predict seniority with the project's custom, from-scratch decision tree.",
    ),
    "Experience Classifier (SVM)": (
        "Experience Classifier",
        "Selected V6 linear SVM using TF-IDF, experience cues, and company patterns.",
    ),
    "Model Evaluation": (
        "Model Evaluation",
        "Saved V6 validation and held-out retest results.",
    ),
    "Career Path Finder": (
        "Career Path Finder",
        "Compare BFS, DFS, and A* on the same start and goal.",
    ),
    "Live Job Feed": (
        "Live Job Feed",
        "Arbeitnow postings, TF-IDF recommendations, and skill-gap analysis.",
    ),
    "Career Tools": (
        "Career Tools",
        "Low-memory career intelligence reusing SQLite live jobs and loaded historical data.",
    ),
    "Application Tracker": (
        "Application Tracker",
        "Track saved applications from first save through offer or rejection.",
    ),
}

NAV_GROUPS = [
    ("Analytics & Market", [
        ("Market Overview", "Market Overview", ":material/dashboard:"),
        ("Salary & Outliers", "Salary & Outliers", ":material/payments:"),
        ("Live Job Feed", "Live Job Feed", ":material/sensors:"),
    ]),
    ("ML Models", [
        ("KNN Recommendations", "KNN Recommendations", ":material/auto_awesome:"),
        ("K-Means Clustering", "K-Means Clustering", ":material/scatter_plot:"),
        ("Decision Tree", "Decision Tree", ":material/account_tree:"),
        ("Experience Classifier", "Experience Classifier (SVM)", ":material/memory:"),
        ("Model Evaluation", "Model Evaluation", ":material/assessment:"),
    ]),
    ("Workspace", [
        ("Career Path Finder", "Career Path Finder", ":material/explore:"),
        ("Career Tools", "Career Tools", ":material/build:"),
        ("Application Tracker", "Application Tracker", ":material/view_kanban:"),
    ]),
]

_ICON_PATHS = {
    "work": (
        '<rect x="2" y="7" width="20" height="14" rx="2"></rect>'
        '<path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"></path>'
    ),
    "briefcase": (
        '<rect x="2" y="7" width="20" height="14" rx="2"></rect>'
        '<path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"></path>'
    ),
    "trending_up": (
        '<path d="m22 7-8.5 8.5-5-5L2 17"></path>'
        '<path d="M16 7h6v6"></path>'
    ),
    "payments": (
        '<rect x="2" y="5" width="20" height="14" rx="2"></rect>'
        '<path d="M2 10h20"></path>'
        '<path d="M6 15h4"></path>'
    ),
    "category": (
        '<rect x="3" y="3" width="7" height="7" rx="1"></rect>'
        '<rect x="14" y="3" width="7" height="7" rx="1"></rect>'
        '<rect x="3" y="14" width="7" height="7" rx="1"></rect>'
        '<rect x="14" y="14" width="7" height="7" rx="1"></rect>'
    ),
    "layers": (
        '<path d="m12 2 9 5-9 5-9-5 9-5Z"></path>'
        '<path d="m3 12 9 5 9-5"></path>'
        '<path d="m3 17 9 5 9-5"></path>'
    ),
    "description": (
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>'
        '<path d="M14 2v6h6"></path>'
        '<path d="M16 13H8"></path>'
        '<path d="M16 17H8"></path>'
        '<path d="M10 9H8"></path>'
    ),
    "database": (
        '<ellipse cx="12" cy="5" rx="9" ry="3"></ellipse>'
        '<path d="M3 5v14a9 3 0 0 0 18 0V5"></path>'
        '<path d="M3 12a9 3 0 0 0 18 0"></path>'
    ),
}


def icon_svg(name, size=20):
    path = _ICON_PATHS.get(name, _ICON_PATHS["work"])
    return (
        f'<svg class="cl-svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round">{path}</svg>'
    )


def _select_menu(value):
    st.session_state.menu = value


def brand_html():
    radar = (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="9"></circle>'
        '<circle cx="12" cy="12" r="4"></circle>'
        '<path d="M12 12l6-6"></path></svg>'
    )
    return (
        '<div class="cl-brand">'
        f'<div class="cl-brand-mark">{radar}</div>'
        '<div><div class="cl-brand-title">CareerLens</div>'
        '<div class="cl-brand-sub">Job Market Intelligence</div></div>'
        "</div>"
    )


def render_topbar(menu):
    db_ready = os.path.exists(os.path.join("data", "live_jobs.db"))
    sync_class = "cl-sync" if db_ready else "cl-sync off"
    sync_text = "SQLite Synced" if db_ready else "SQLite Ready"
    st.markdown(
        '<div class="cl-topbar">'
        '<div class="cl-crumbs"><span>CareerLens</span>'
        '<span class="sep">›</span>'
        f"<strong>{html.escape(menu)}</strong></div>"
        '<div class="cl-top-actions">'
        f'<span class="{sync_class}"><span class="dot"></span>{sync_text}</span>'
        '<span class="cl-deploy">Deploy</span>'
        "</div></div>",
        unsafe_allow_html=True,
    )


def render_page_header(menu):
    title, subtitle = PAGE_META.get(menu, (menu, ""))
    st.markdown(
        '<div class="cl-page-head">'
        f"<h1>{html.escape(title)}</h1>"
        f"<p>{html.escape(subtitle)}</p>"
        "</div>",
        unsafe_allow_html=True,
    )


def kpi_card(label, value, sub="", icon="insights", tone="emerald"):
    return (
        '<div class="cl-kpi">'
        "<div>"
        f'<p class="cl-kpi-label">{html.escape(str(label))}</p>'
        f'<p class="cl-kpi-value">{html.escape(str(value))}</p>'
        f'<p class="cl-kpi-sub">{html.escape(str(sub))}</p>'
        "</div>"
        f'<div class="cl-kpi-icon {tone}">{icon_svg(icon)}</div>'
        "</div>"
    )


def summary_card(label, value, tone="slate"):
    return (
        f'<div class="cl-summary {tone}">'
        f'<div class="label">{html.escape(str(label))}</div>'
        f'<div class="value">{html.escape(str(value))}</div>'
        "</div>"
    )


def style_axes(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, alpha=0.85)
        ax.set_axisbelow(True)
    ax.tick_params(colors=SLATE, labelsize=9)
    return ax


def load_dataset_into_state(uploaded=None):
    """Load the uploaded CSV or the local dataset into session state."""
    try:
        if uploaded is not None:
            frame = prepare_dataset(pd.read_csv(uploaded, low_memory=True))
        else:
            frame = load_and_inspect_data()
        if isinstance(frame, str):
            st.error(frame)
            return False
        st.session_state.data = clean_data(frame, inplace=True)
        st.session_state.pop("skill_demand_cache", None)
        st.session_state.pop("resume_match_cache", None)
        return True
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError, FileNotFoundError) as exc:
        st.error(f"Could not load this CSV: {exc}")
        return False


# --- SESSION STATE ---
if 'data' not in st.session_state:
    st.session_state.data = None
if "menu" not in st.session_state:
    st.session_state.menu = "Market Overview"

# Sidebar
with st.sidebar:
    st.markdown(brand_html(), unsafe_allow_html=True)

    for section, items in NAV_GROUPS:
        st.markdown(
            f'<div class="cl-nav-section">{html.escape(section)}</div>',
            unsafe_allow_html=True,
        )
        for label, value, icon in items:
            st.button(
                label,
                key=f"nav_{value}",
                icon=icon,
                use_container_width=True,
                type="primary" if st.session_state.menu == value else "secondary",
                on_click=_select_menu,
                args=(value,),
            )

    st.markdown("---")
    st.markdown(
        '<div class="cl-source-label">Dataset Source</div>',
        unsafe_allow_html=True,
    )
    uploaded_dataset = st.file_uploader(
        "Dataset source CSV",
        type=["csv"],
        label_visibility="collapsed",
        key="dataset_upload",
    )
    load_label = "Load selected CSV" if uploaded_dataset else "Load default dataset"
    if st.button(
        load_label,
        key="load_dataset",
        icon=":material/database:",
        type="primary",
        use_container_width=True,
    ):
        with st.spinner("Loading dataset..."):
            if load_dataset_into_state(uploaded_dataset):
                st.success(f"Loaded {len(st.session_state.data):,} records.")
    st.markdown(
        '<div class="cl-side-hint">Default: dataset/postings.csv</div>',
        unsafe_allow_html=True,
    )
    if st.session_state.data is not None:
        st.markdown(
            f'<div class="cl-side-status"><span class="dot"></span>'
            f'{len(st.session_state.data):,} rows loaded</div>',
            unsafe_allow_html=True,
        )

menu = st.session_state.menu

render_topbar(menu)
render_page_header(menu)


def render_empty_state():
    st.markdown(
        '<div class="cl-empty">'
        '<div class="icon">' + icon_svg("database", 26) + "</div>"
        "<h3>Load a dataset to begin</h3>"
        "<p>Use <strong>Load default dataset</strong> for the local Kaggle corpus, "
        "or upload a compatible CSV from the sidebar.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    if st.button("Load default dataset", icon=":material/database:", type="primary"):
        with st.spinner("Loading dataset..."):
            if load_dataset_into_state():
                st.rerun()


if st.session_state.data is None and menu not in {"Live Job Feed", "Career Tools", "Application Tracker", "Experience Classifier (SVM)", "Model Evaluation"}:
    render_empty_state()
else:
    # Agar Live Job Feed select nahi hai tabhi data load karein
    if menu not in {"Live Job Feed", "Career Tools", "Application Tracker", "Experience Classifier (SVM)", "Model Evaluation"}:
        df = st.session_state.data

    # ==========================================
    # 1. MARKET OVERVIEW
    # ==========================================
    if menu == "Market Overview":
        # Cache lightweight summary in session_state instead of hashing a 450MB Series.
        cache_key = (id(df), len(df))
        cached_skills = st.session_state.get("skill_demand_cache")
        if cached_skills and cached_skills[0] == cache_key:
            skills, demands, top_skill = cached_skills[1]
        else:
            with st.spinner("Analyzing job skills..."):
                skills, demands, top_skill = calculate_skill_demand(df['description'])
            st.session_state.skill_demand_cache = (cache_key, (skills, demands, top_skill))
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(
                kpi_card("Jobs analysed", f"{df.shape[0]:,}", "Historical corpus", "work", "emerald"),
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                kpi_card("Top tracked skill", top_skill, "Across job descriptions", "trending_up", "teal"),
                unsafe_allow_html=True,
            )
        with col3:
            st.markdown(
                kpi_card("Median salary", f"${df['salary'].median():,.0f}", "Annual USD", "payments", "amber"),
                unsafe_allow_html=True,
            )
        with col4:
            st.markdown(
                kpi_card("Job categories", f"{df['job_title'].nunique():,}", "Unique job titles", "category", "slate"),
                unsafe_allow_html=True,
            )

        col_chart1, col_chart2 = st.columns([1.5, 1])
        with col_chart1:
            with st.container(border=True, key="card_skill"):
                st.markdown('<div class="cl-section-title">Skill demand (% of postings)</div>', unsafe_allow_html=True)
                fig1, ax1 = plt.subplots(figsize=(8, 3.8))
                fig1.patch.set_facecolor('white')
                ax1.barh(skills[::-1], demands[::-1], color=EMERALD, height=0.58)
                for i, v in enumerate(demands[::-1]):
                    ax1.text(v + 1.5, i, f"{v}%", va='center', color=SLATE, fontsize=10)
                ax1.set_xticks([])
                style_axes(ax1, grid_axis="x")
                ax1.spines['left'].set_visible(False)
                st.pyplot(fig1, use_container_width=True)
                plt.close(fig1)

        with col_chart2:
            with st.container(border=True, key="card_titles"):
                st.markdown('<div class="cl-section-title">Top job titles</div>', unsafe_allow_html=True)
                top_titles = df['job_title'].value_counts().head(5).reset_index()
                top_titles.columns = ['Title', 'Postings']
                st.dataframe(top_titles, hide_index=True, use_container_width=True)

    # ==========================================
    # 2. SALARY & OUTLIERS
    # ==========================================
    elif menu == "Salary & Outliers":
        col_input1, col_input2, col_input3, col_input4 = st.columns(4)
        with col_input1: st.text_input("Salary field", "salary", disabled=True)
        with col_input2: st.text_input("Method", "Z-score + IQR", disabled=True)
        with col_input3: z_thresh = st.number_input(
    "Z threshold", min_value=0.5, value=3.0, step=0.5
)
        with col_input4: st.text_input("Currency / unit", "USD / year", disabled=True)
        
        if st.button("Run Analysis"):
            outliers_z, count_z = detect_zscore_outliers(df, threshold=z_thresh)
            outliers_iqr, stats_iqr = detect_iqr_outliers(df)
            col_metric1, col_metric2, col_metric3 = st.columns(3)

            with col_metric1:
                st.metric("Valid Salary Records", df["salary"].notna().sum())

            with col_metric2:
                st.metric("Z-score Outliers", count_z)

            with col_metric3:
                st.metric("IQR Outliers", len(outliers_iqr))

            # Salary distribution and IQR outlier boundaries
            valid_salaries = pd.to_numeric(
                df["salary"], errors="coerce"
            )
            valid_salaries = valid_salaries[
                np.isfinite(valid_salaries) & (valid_salaries > 0)
            ]

            if not valid_salaries.empty and stats_iqr:
                st.subheader("Salary Distribution & IQR Boundaries")

                fig, ax = plt.subplots(figsize=(10, 4))
                # Limit the chart range to improve readability.
                # Outlier calculations still use all valid salaries.
                display_limit = valid_salaries.quantile(0.99)
                display_salaries = valid_salaries[
                    valid_salaries <= display_limit
                ]

                ax.hist(
                    display_salaries,
                    bins=50,
                    color=EMERALD,
                    alpha=0.82,
                    edgecolor="white"
                )
                ax.set_xlim(0, display_limit)

                ax.axvline(
                    stats_iqr["Lower Fence"],
                    color=AMBER,
                    linestyle="--",
                    label="IQR Lower Fence"
                )
                ax.axvline(
                    stats_iqr["Upper Fence"],
                    color=ROSE,
                    linestyle="--",
                    label="IQR Upper Fence"
                )

                ax.set_xlabel("Annual Salary (USD)")
                ax.set_ylabel("Number of Job Postings")
                style_axes(ax, grid_axis="y")
                ax.legend(frameon=False, fontsize=9)

                st.pyplot(fig, use_container_width=True)
                plt.close(fig)



    # ==========================================
    # 3. KNN RECOMMENDATIONS
    # ==========================================
    elif menu == "KNN Recommendations":
        col1, col2 = st.columns(2)

        with col1:
            target_salary = st.number_input(
                "Target Annual Salary (USD)",
                min_value=1,
                value=80000,
                step=5000
            )

        with col2:
            k_neighbors = st.number_input(
                "Number of Neighbors (K)",
                min_value=1,
                max_value=20,
                value=5,
                step=1
            )

        if st.button("Find Recommendations"):
            nearest_jobs = get_knn_recommendations(
                df, target_salary, k=int(k_neighbors)
            )

            if nearest_jobs.empty:
                st.warning("No matching jobs with valid salaries were found.")
            else:
                # Use labeled neighbors for job-level prediction.
                labeled_df = df.copy()

                if "job_level" in labeled_df.columns:
                    levels = labeled_df["job_level"].astype("string").str.strip()
                    valid_levels = (
                        levels.notna()
                        & levels.ne("")
                        & ~levels.str.lower().isin(["none", "nan", "null", "unknown"])
                    ).fillna(False)
                    labeled_df = labeled_df.loc[valid_levels]
                else:
                    labeled_df = labeled_df.iloc[0:0]

                labeled_neighbors = get_knn_recommendations(
                    labeled_df, target_salary, k=int(k_neighbors)
                )
                predicted_level = predict_job_level(labeled_neighbors)

                st.success(
                    f"Found {len(nearest_jobs)} nearest job postings."
                )

                if predicted_level is not None:
                    st.metric("Predicted Job Level", predicted_level)
                else:
                    st.info("Job level unavailable for these recommendations.")

                display_columns = [
                    col for col in
                    ["job_title", "company", "salary", "job_level", "distance"]
                    if col in nearest_jobs.columns
                ]

                st.dataframe(
                    nearest_jobs[display_columns],
                    hide_index=True,
                    use_container_width=True
                )

    # ==========================================
    # 4. K-MEANS CLUSTERING
    # ==========================================
    elif menu == "K-Means Clustering":
        st.caption(
            "One-dimensional K-Means: groups jobs by annual salary. "
            "Job index is used only for visualization."
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.text_input("Clustering feature", "salary", disabled=True)

        with col2:
            k_clusters = st.number_input(
                "K (clusters)", min_value=2, max_value=8, value=3
            )

        with col3:
            st.text_input("Max iterations", "100", disabled=True)

        apply_iqr = st.checkbox(
            "Exclude salary outliers using IQR",
            value=True
        )

        if st.button("Run K-Means"):
            # Slice only the salary column so we do not copy large text descriptions.
            salaries = pd.to_numeric(df["salary"], errors="coerce")
            valid_mask = np.isfinite(salaries) & (salaries > 0)

            if apply_iqr and valid_mask.any():
                valid = salaries.loc[valid_mask]
                q1 = valid.quantile(0.25)
                q3 = valid.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                valid_mask &= (salaries >= lower) & (salaries <= upper)

            clustering_df = pd.DataFrame({"salary": salaries.loc[valid_mask]})

            clustered_df, centroids = run_kmeans(
                clustering_df, column="salary", k=k_clusters
            )

            st.caption(
                f"Clustered {len(clustered_df):,} postings · "
                f"IQR filtering {'enabled' if apply_iqr else 'disabled'}"
            )
            
            col_chart1, col_chart2 = st.columns([1.5, 1])
            with col_chart1:
                st.subheader("Cluster plot")
                fig, ax = plt.subplots(figsize=(8, 5))
                fig.patch.set_facecolor('white')
                colors = [EMERALD, AMBER, '#6366F1', ROSE, '#14B8A6']
                
                for i in range(k_clusters):
                    cluster_data = clustered_df[clustered_df['cluster'] == i]
                    ax.scatter(cluster_data.index, cluster_data['salary'], c=colors[i % len(colors)], label=f'Cluster {i}', alpha=0.6)
                
                for i, centroid in enumerate(centroids):
                    cluster_data = clustered_df[
                        clustered_df["cluster"] == i
                    ]

                    if cluster_data.empty:
                        continue

                    centroid_x = np.mean(
                        cluster_data.index.to_numpy(dtype=float)
                    )

                    ax.scatter(
                        centroid_x,
                        centroid[0],
                        c=colors[i % len(colors)],
                        marker="X",
                        s=200,
                        edgecolors="black",
                        zorder=5
                    )
                
                ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
                ax.set_xlabel("Job Index", color=SLATE)
                ax.set_ylabel("Annual Salary (USD)", color=SLATE)
                style_axes(ax, grid_axis="y")
                ax.legend(frameon=False, fontsize=9)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
                
            with col_chart2:
                st.subheader("Centroids and sizes")
                summary = clustered_df.groupby('cluster')['salary'].agg(['count', 'mean']).reset_index()
                summary.columns = ['Cluster', 'Size', 'Avg Salary']
                summary['Avg Salary'] = summary['Avg Salary'].apply(lambda x: f"${x:,.0f}")
                st.dataframe(summary, hide_index=True, use_container_width=True)

    # ==========================================
    # ==========================================
    # 5. DECISION TREE
    # ==========================================
    elif menu == "Experience Classifier (SVM)":
        st.markdown(
            '<div class="cl-section-title">Classify a job posting</div>'
            '<div class="cl-section-sub">Paste the title, company, and description for the most reliable result.</div>',
            unsafe_allow_html=True,
        )
        with st.form("svm_experience_form"):
            title = st.text_input("Job title", value="Software Engineer")
            company = st.text_input("Company (optional)")
            description = st.text_area("Job description (recommended)", height=220)
            submitted = st.form_submit_button("Predict experience level")
        if submitted:
            if not title.strip():
                st.warning("Enter a job title.")
            else:
                try:
                    with st.spinner("Predicting experience level..."):
                        label = predict_level(get_experience_model(), title, description, company)
                    st.success(f"Predicted job level: {label}")
                    st.caption("An estimated experience category, not an eligibility or hiring decision. Missing descriptions or unfamiliar companies may reduce reliability.")
                except Exception as exc:
                    st.error(f"Unable to load or run the experience classifier: {exc}")
        st.info("V6 held-out retest accuracy: 83.11% (18,972 records). Validation accuracy: 83.54%. The test partition was evaluated in earlier experiments. The original Decision Tree remains available for comparison.")

    elif menu == "Model Evaluation":
        render_model_evaluation()

    elif menu == "Decision Tree":
        col1, col2 = st.columns(2)

        with col1:
            job_title = st.text_input(
                "Job title",
                value="Senior Python Developer"
            )

        with col2:
            test_salary = st.number_input(
                "Annual salary (USD)",
                min_value=1,
                max_value=1000000,
                value=95000,
                step=5000
            )

        depth = st.slider("Maximum tree depth", 1, 10, 3)

        if st.button("Train & Predict"):
            # Slice only required columns to avoid copying huge job descriptions.
            salaries = pd.to_numeric(df["salary"], errors="coerce")
            valid_mask = (
                df["job_level"].notna()
                & np.isfinite(salaries)
                & (salaries > 0)
            )

            if int(valid_mask.sum()) < 2:
                st.error("Not enough valid training records.")
            else:
                valid_sal = salaries.loc[valid_mask]
                q1 = valid_sal.quantile(0.25)
                q3 = valid_sal.quantile(0.75)
                iqr = q3 - q1

                inlier_mask = valid_mask & salaries.between(
                    q1 - 1.5 * iqr,
                    q3 + 1.5 * iqr
                )
                training_df = df.loc[inlier_mask, ["job_title", "salary", "job_level"]]

                features = extract_features(training_df)
                X = features.to_numpy()
                y = training_df["job_level"].to_numpy()

                with st.spinner("Training Decision Tree..."):
                    tree = build_tree(X, y, max_depth=depth)

                sample = pd.DataFrame({
                    "job_title": [job_title],
                    "salary": [test_salary]
                })

                sample_features = extract_features(sample)
                sample_features = sample_features[features.columns]
                sample_values = sample_features.iloc[0].to_numpy()

                prediction = predict(tree, sample_values)

                st.success(f"Predicted job level: {prediction}")
                st.caption(
                    f"Trained on {len(training_df):,} records "
                    f"using {X.shape[1]} features"
                )

                col_tree, col_pred = st.columns([2, 1])

                with col_tree:
                    st.subheader("Decision path")

                    current_node = tree

                    while current_node.value is None:
                        feature_idx = current_node.feature
                        feature_name = features.columns[feature_idx]
                        threshold = current_node.threshold
                        value = sample_values[feature_idx]

                        if value <= threshold:
                            st.markdown(
                                f'<p class="decision-tree-result-text">'
                                f'{feature_name}: {value:,.0f} '
                                f'≤ {threshold:,.0f} → Left</p>',
                                unsafe_allow_html=True
                            )
                            current_node = current_node.left
                        else:
                            st.markdown(
                                f'<p class="decision-tree-result-text">'
                                f'{feature_name}: {value:,.0f} '
                                f'&gt; {threshold:,.0f} → Right</p>',
                                unsafe_allow_html=True
                            )
                            current_node = current_node.right

                    st.markdown(
                        f'<p class="decision-tree-result-text">'
                        f'Leaf prediction: <strong>{current_node.value}</strong></p>',
                        unsafe_allow_html=True
                    )

                with col_pred:
                    st.subheader("Prediction")
                    st.markdown(
                        '<p class="decision-tree-result-text"><strong>Job level</strong></p>',
                        unsafe_allow_html=True
                    )
                    st.info(prediction)
    # ==========================================
    # 6. CAREER PATH FINDER
    # ==========================================
    elif menu == "Career Path Finder":
        col1, col2, col3, col4 = st.columns(4)
        all_nodes = list(CAREER_GRAPH.keys())
        with col1: start_node = st.selectbox("Current skills", all_nodes, index=0)
        with col2: goal_node = st.selectbox("Target role", all_nodes, index=len(all_nodes)-1)
        with col3: st.text_input("Algorithm", "Compare BFS, DFS, A*", disabled=True)
        with col4: st.text_input("Cost unit", "Learning hours", disabled=True)
        
        if st.button("Find Path"):
            with st.container(border=True, key="card_career"):
                st.markdown('<div class="cl-section-title">Career graph (highlighted: A* route)</div>', unsafe_allow_html=True)
            
                G = nx.DiGraph()
                for node, edges in CAREER_GRAPH.items():
                    for neighbor, weight in edges.items():
                        G.add_edge(node, neighbor, weight=weight)
                    
                fig, ax = plt.subplots(figsize=(10, 4))
                fig.patch.set_facecolor('white')
            
                pos = nx.spring_layout(G, k=1.5, seed=42)
            
                nx.draw_networkx_nodes(G, pos, node_size=3200, node_color=DEEP_GREEN, ax=ax)
                node_labels = {
                    "Machine Learning": "Machine\nLearning",
                    "Data Scientist": "Data\nScientist",
                    "Visualization": "Visualization",
                }

                labels = {node: node_labels.get(node, node) for node in G.nodes()}

                nx.draw_networkx_labels(
                    G, pos,
                    labels=labels,
                    font_color='white',
                    font_size=8,
                    font_weight='bold',
                    ax=ax
                )
                a_path, a_cost = a_star(CAREER_GRAPH, start_node, goal_node)

                highlighted_edges = set(zip(a_path, a_path[1:])) if a_path else set()

                edge_colors = [
                    EMERALD if edge in highlighted_edges else '#CBD5E1'
                    for edge in G.edges()
                ]

                edge_widths = [
                    3.5 if edge in highlighted_edges else 1.5
                    for edge in G.edges()
                ]

                nx.draw_networkx_edges(
                    G, pos,
                    arrowstyle='->',
                    arrowsize=20,
                    edge_color=edge_colors,
                    width=edge_widths,
                    ax=ax
                )
            
                ax.axis('off')
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            
                st.markdown('<div class="cl-section-title">Algorithm comparison</div>', unsafe_allow_html=True)
                bfs_path, bfs_cost = bfs(CAREER_GRAPH, start_node, goal_node)
                dfs_path, dfs_cost = dfs(CAREER_GRAPH, start_node, goal_node)
                a_path, a_cost = a_star(CAREER_GRAPH, start_node, goal_node)
            
                algo_df = pd.DataFrame({
                    "Algorithm": ["BFS", "DFS", "A*"],
                    "Path": [" → ".join(bfs_path) if bfs_path else "None", " → ".join(dfs_path) if dfs_path else "None", " → ".join(a_path) if a_path else "None"],
                    "Edges": [len(bfs_path)-1 if bfs_path else 0, len(dfs_path)-1 if dfs_path else 0, len(a_path)-1 if a_path else 0],
                    "Cost": [f"{calculate_path_cost(CAREER_GRAPH, path)*40} h" if path else "N/A" for path in (bfs_path, dfs_path, a_path)]
                })
                st.dataframe(algo_df, hide_index=True, use_container_width=True)
    # ==========================================
    # 7. LIVE JOB FEED
    # ==========================================
    elif menu == "Live Job Feed":
        st.caption("Live postings from Arbeitnow. No API key is required; saved jobs remain available offline.")
        status = get_live_jobs_status()
        if st.button("Refresh Live Jobs", type="primary"):
            try:
                with st.spinner("Fetching latest jobs..."):
                    result = fetch_arbeitnow_jobs()
                    stats = upsert_live_jobs(normalize_live_jobs(result["jobs"]))
                st.success(f"Fetched {result['total_received']}; inserted {stats['inserted']}, updated {stats['updated']}, unchanged {stats['skipped']}.")
                status = get_live_jobs_status()
            except (JobFetchError, ValueError) as exc:
                record_refresh_error(str(exc))
                st.error(f"Refresh failed: {exc}. Stored jobs are still available below.")

        st.caption(f"Stored jobs: {status['total_jobs']} | Last refresh: {status['last_refresh_at'] or 'Never'}")
        jobs = load_live_jobs(columns=CAREER_TOOLS_LIVE_COLUMNS)
        if jobs.empty:
            st.info("No saved live jobs yet. Use Refresh Live Jobs to load them.")
        else:
            f1, f2, f3, f4 = st.columns(4)
            keyword = f1.text_input("Keyword")
            location_filter = f2.text_input("Location")
            remote_filter = f3.selectbox("Work mode", ["All", "Remote", "On-site"])
            freshness_quick = f4.selectbox(
                "Freshness filter",
                ["All", "Fresh", "Aging", "Stale / possibly outdated", "Missing / Invalid Date"],
            )
            mask = np.ones(len(jobs), dtype=bool)
            if keyword:
                text = jobs[["job_title", "company", "skills", "tags"]].fillna("").agg(" ".join, axis=1)
                mask &= text.str.contains(keyword, case=False, regex=False).to_numpy()
            if location_filter:
                mask &= jobs["location"].fillna("").str.contains(location_filter, case=False, regex=False).to_numpy()
            if remote_filter != "All":
                mask &= (jobs["remote"] == (remote_filter == "Remote")).to_numpy()
            visible = jobs if mask.all() else jobs.loc[mask]

            fresh_table, fresh_summary = evaluate_jobs_freshness(
                visible,
                fresh_days=st.session_state.get("cfg_fresh_days", DEFAULT_FRESH_DAYS),
                aging_days=st.session_state.get("cfg_aging_days", DEFAULT_AGING_DAYS),
                source_mode="Live only",
                freshness_filter=freshness_quick,
                sort_by="newest",
            )
            if freshness_quick != "All" and not fresh_table.empty:
                visible = visible[visible["job_id"].isin(set(fresh_table["job_id"]))]
            elif freshness_quick != "All" and fresh_table.empty:
                visible = visible.iloc[0:0]

            st.caption(
                f"Feed Freshness — 🟢 Fresh: {fresh_summary['Fresh']} | "
                f"🟡 Aging: {fresh_summary['Aging']} | "
                f"🟠 Stale / possibly outdated: {fresh_summary['Stale / possibly outdated']} | "
                f"⚪ Missing/Invalid date: {fresh_summary['Missing / Invalid Date']}"
            )
            feed_display = fresh_table[[
                "job_title", "company", "location", "freshness_badge",
                "age_days", "published_date", "last_checked", "url",
            ]].rename(columns={
                "job_title": "Job Title",
                "company": "Company",
                "location": "Location",
                "freshness_badge": "Freshness",
                "age_days": "Age (days)",
                "published_date": "Published Date",
                "last_checked": "Last Checked",
                "url": "URL",
            })
            st.dataframe(
                feed_display,
                hide_index=True,
                use_container_width=True,
                column_config={"URL": st.column_config.LinkColumn("Job Link")},
            )

            st.subheader("KNN job recommendations")
            p1, p2, p3, p4 = st.columns(4)
            skills = p1.text_input("Your skills", placeholder="Python, SQL, Tableau")
            title = p2.text_input("Preferred role", placeholder="Data Analyst")
            preference = p3.selectbox("Remote preference", ["Any", "Remote", "On-site"])
            recommendation_k = p4.number_input("Matches (K)", min_value=1, max_value=20, value=5)
            p5, p6 = st.columns(2)
            preferred_location = p5.text_input("Preferred location", placeholder="Berlin")
            employment_type = p6.text_input("Employment type", placeholder="Full Time")
            if st.button("Find matching jobs"):
                recommendations = recommend_live_jobs(
                    visible, skills=skills, preferred_title=title,
                    location=preferred_location, employment_type=employment_type,
                    remote_preference=preference, k=recommendation_k,
                )
                if recommendations.empty:
                    st.warning("No matches found. Add skills or broaden filters.")
                else:
                    st.dataframe(recommendations, hide_index=True, use_container_width=True)
                    st.caption("Match score is text similarity, not a hiring probability.")

            st.subheader("Live market snapshot")
            a1, a2, a3 = st.columns(3)
            a1.bar_chart(visible["job_title"].value_counts().head(10))
            a2.bar_chart(visible["location"].value_counts().head(10))
            a3.bar_chart(skill_demand(visible))

            st.subheader("Skill gap analyzer")
            gap_skills = st.text_input("Skills you already have", key="gap_skills", placeholder="Python, SQL")
            gap_role = st.text_input("Target role for gap analysis", key="gap_role", placeholder="Data Analyst")
            if st.button("Analyze skill gap"):
                if gap_role.strip():
                    role_mask = visible["job_title"].fillna("").str.contains(
                        gap_role.strip(), case=False, regex=False
                    )
                    matching_jobs = visible.loc[role_mask]
                else:
                    matching_jobs = visible

                sample_size = len(matching_jobs)
                st.caption(f"Analyzed {sample_size} matching job posting(s).")

                if sample_size == 0:
                    st.info("No matching jobs found. Try another role or clear the job filters.")
                else:
                    if sample_size < 5:
                        st.warning(
                            "Limited data: fewer than 5 matching job postings. "
                            "Skill recommendations may not represent the wider job market."
                        )

                    matched, missing = skill_gap(gap_skills, matching_jobs)
                    st.success(
                        "You already match: "
                        + (", ".join(matched) or "No common listed skills yet.")
                    )
                    st.warning(
                        "Skills mentioned in postings to consider learning: "
                        + (", ".join(missing[:10]) or "No additional skills found.")
                    )
                    st.caption(
                        "Skills are ranked by keyword frequency in matching job postings, "
                        "not by verified importance or mandatory requirements."
                    )

            st.subheader("Save a job application")
            selectable = visible[["job_id", "job_title", "company", "url"]].copy()
            if selectable.empty:
                st.info("Clear filters to save a job application.")
            else:
                selectable["label"] = selectable["job_title"] + " — " + selectable["company"]
                selected = st.selectbox("Live job", selectable["label"], key="application_job")
                if st.button("Save application"):
                    job = selectable.loc[selectable["label"] == selected].iloc[0]
                    add_application(job.to_dict())
                    st.success("Application saved. Manage its status in Application Tracker.")

    elif menu == "Application Tracker":
        applications = load_applications()
        if applications.empty:
            st.info("Save a live job from Live Job Feed to start tracking applications.")
        else:
            counts = applications["status"].value_counts()
            status_order = ["Saved", "Applied", "Interview", "Offer", "Rejected"]
            status_tones = {"Saved": "slate", "Applied": "teal", "Interview": "teal", "Offer": "green", "Rejected": "rose"}
            status_cols = st.columns(5)
            for col, status in zip(status_cols, status_order):
                col.markdown(
                    summary_card(status, f"{int(counts.get(status, 0)):,}", status_tones[status]),
                    unsafe_allow_html=True,
                )
            st.bar_chart(counts)
            st.dataframe(applications[["job_title", "company", "status", "applied_at", "url", "notes"]], hide_index=True, use_container_width=True)
            selected_id = st.selectbox("Application to update", applications["application_id"])
            new_status = st.selectbox("New status", ["Saved", "Applied", "Interview", "Offer", "Rejected"])
            if st.button("Update application status"):
                update_application_status(int(selected_id), new_status)
                st.rerun()

    elif menu == "Career Tools":
        live_jobs = load_live_jobs(columns=CAREER_TOOLS_LIVE_COLUMNS)
        historical = st.session_state.get("data")

        c1, c2, c3 = st.columns(3)
        resume_name = st.session_state.get("resume_name", "None uploaded")
        has_resume = bool(st.session_state.get("resume_text"))
        with c1:
            st.markdown(
                kpi_card("Stored Live Jobs", f"{len(live_jobs):,}", "Arbeitnow SQLite feed", "briefcase", "emerald"),
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                kpi_card(
                    "Loaded Historical Jobs",
                    f"{len(historical):,}" if historical is not None else "Not loaded",
                    "CSV baseline",
                    "layers",
                    "teal",
                ),
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                kpi_card(
                    "Active Resume",
                    resume_name,
                    "Parsed in memory" if has_resume else "Upload in Resume Analyzer",
                    "description",
                    "slate",
                ),
                unsafe_allow_html=True,
            )

        tab_forecast, tab_resume, tab_match, tab_compare, tab_skill_trends, tab_freshness = st.tabs([
            "1. Job Demand Forecasting",
            "2. Resume Analyzer & Roadmap",
            "3. Resume–Job Match",
            "4. Career Role Comparison",
            "5. Emerging vs Declining Skills",
            "6. Job Expiry & Freshness",
        ])

        # --------------------------------------------------
        # TAB 1: JOB DEMAND FORECASTING
        # --------------------------------------------------
        with tab_forecast:
            st.subheader("Job Demand Forecasting & Market Trends")
            category_options = ["All"] + CORE_ROLES + [cat for cat, _ in ROLE_CATEGORIES]
            top_live_skills = list(skill_demand(live_jobs, 15).index) if not live_jobs.empty else []
            skill_options = ["All"] + (top_live_skills or ["Python", "SQL", "JavaScript", "Docker", "AWS", "Machine Learning"])

            fc1, fc2, fc3, fc4 = st.columns(4)
            role_filter = fc1.selectbox("Role or Category filter", category_options, key="fc_role")
            skill_filter = fc2.selectbox("Skill filter", skill_options, key="fc_skill")
            gran_label = fc3.selectbox("Time granularity", ["Auto", "Monthly (M)", "Weekly (W)", "Daily (D)"], key="fc_gran")
            horizon = fc4.number_input("Forecast horizon (periods)", min_value=1, max_value=6, value=3, key="fc_horizon")

            gran_map = {"Auto": "auto", "Monthly (M)": "M", "Weekly (W)": "W", "Daily (D)": "D"}
            trend = forecast_demand(
                live_jobs,
                historical_jobs=historical,
                role_filter="" if role_filter == "All" else role_filter,
                skill_filter="" if skill_filter == "All" else skill_filter,
                granularity=gran_map[gran_label],
                horizon=int(horizon),
            )

            hist_snap = trend.attrs.get("historical_snapshot_count", 0)
            if hist_snap > 0:
                st.caption(
                    f"Historical CSV snapshot matching filter: **{hist_snap:,} postings** "
                    "(default historical CSV has no timestamp column, so time-series uses dated postings)."
                )

            if trend.empty:
                st.info("No dated job postings match the current filters. Refresh Live Jobs or broaden filters.")
            else:
                st.info(trend.attrs.get("status_message", ""))
                actual_df = trend[trend["record_type"] == "Actual"]
                forecast_df = trend[trend["record_type"] == "Forecast"]

                fig_fc, ax_fc = plt.subplots(figsize=(9, 3.6))
                fig_fc.patch.set_facecolor("white")

                x_actual = list(range(len(actual_df)))
                y_actual = actual_df["actual_jobs"].astype(float).tolist()
                ax_fc.plot(
                    x_actual,
                    y_actual,
                    marker="o",
                    linewidth=2.2,
                    color=EMERALD,
                    label="Actual Demand (Observed)",
                )

                if not forecast_df.empty and trend["forecast_jobs"].notna().any():
                    x_forecast = list(range(len(actual_df) - 1, len(actual_df) + len(forecast_df)))
                    y_forecast = [y_actual[-1]] + forecast_df["forecast_jobs"].astype(float).tolist()
                    ax_fc.plot(
                        x_forecast,
                        y_forecast,
                        marker="s",
                        linestyle="--",
                        linewidth=2.2,
                        color=AMBER,
                        label="Forecasted Demand (OLS Regression)",
                    )

                all_labels = trend["period"].tolist()
                ax_fc.set_xticks(range(len(all_labels)))
                ax_fc.set_xticklabels(all_labels, rotation=25, ha="right", fontsize=9)
                ax_fc.set_ylabel("Job Postings")
                style_axes(ax_fc, grid_axis="y")
                ax_fc.legend(frameon=False, fontsize=9)
                st.pyplot(fig_fc, use_container_width=True)
                plt.close(fig_fc)

                st.dataframe(
                    trend[["period", "record_type", "actual_jobs", "forecast_jobs"]].rename(
                        columns={
                            "period": "Period",
                            "record_type": "Type",
                            "actual_jobs": "Actual Postings",
                            "forecast_jobs": "Forecasted Postings",
                        }
                    ),
                    hide_index=True,
                    use_container_width=True,
                )

            st.markdown("#### Demand Breakdown by Title, Category, and Skill")
            summaries = demand_summary(live_jobs, historical_jobs=historical, top_n=8)
            s1, s2, s3 = st.columns(3)
            with s1:
                st.caption("Top Job Titles")
                st.dataframe(summaries["titles"], hide_index=True, use_container_width=True)
            with s2:
                st.caption("Top Role Categories")
                st.dataframe(summaries["categories"], hide_index=True, use_container_width=True)
            with s3:
                st.caption("Top In-Demand Skills (Live)")
                st.dataframe(summaries["skills"], hide_index=True, use_container_width=True)

        # --------------------------------------------------
        # TAB 2: RESUME ANALYZER + LEARNING ROADMAP
        # --------------------------------------------------
        with tab_resume:
            st.subheader("Resume Analyzer & Personalized Learning Roadmap")
            ru1, ru2 = st.columns([2, 1])
            resume_file = ru1.file_uploader(
                "Upload resume (PDF or DOCX, max 5 MB — processed in memory only)",
                type=["pdf", "docx"],
            )
            role_choice = ru2.selectbox("Target role", CORE_ROLES + ["Custom..."], key="ra_role")
            if role_choice == "Custom...":
                target_role = st.text_input("Enter custom target role", value="Data Engineer", key="ra_custom_role")
            else:
                target_role = role_choice

            b1, b2 = st.columns([1, 1])
            if b1.button("Analyze Resume"):
                if resume_file is None:
                    st.warning("Please upload a PDF or DOCX resume first.")
                else:
                    try:
                        extracted_text = extract_resume_text(resume_file)
                        st.session_state.resume_text = extracted_text
                        st.session_state.resume_skills = resume_skills(extracted_text)
                        st.session_state.resume_name = resume_file.name
                        st.session_state.pop("resume_match_cache", None)
                        st.success(f"Analyzed '{resume_file.name}' ({len(st.session_state.resume_skills)} skills detected).")
                    except (ValueError, KeyError) as exc:
                        st.error(str(exc))

            if b2.button("Clear Resume from Memory"):
                for key in ("resume_text", "resume_skills", "resume_name", "resume_match_cache"):
                    st.session_state.pop(key, None)
                st.info("Cleared resume text and cached matches from session memory.")

            if st.session_state.get("resume_text"):
                current_skills = st.session_state.get("resume_skills", [])
                plan = build_learning_roadmap(
                    current_skills,
                    live_jobs,
                    target_role,
                    historical_jobs=historical,
                )

                m1, m2, m3 = st.columns(3)
                m1.metric("Detected Resume Skills", len(current_skills))
                m2.metric(f"{target_role} Readiness", f"{plan['readiness_pct']:.0f}%")
                m3.metric("Role Postings Analyzed", f"{plan['live_matches'] + plan['historical_matches']:,}")
                st.caption(f"Requirement source: {plan['data_source']}")

                st.write("**Detected skills in your resume:** " + (", ".join(current_skills) or "None detected"))
                st.success("**Role-ready (matched) skills:** " + (", ".join(plan["matched_skills"]) or "None yet"))
                st.warning("**Missing skills for target role:** " + (", ".join(plan["missing_skills"]) or "None — you cover all listed skills!"))

                if not plan["roadmap_df"].empty:
                    st.markdown("#### Prioritized Learning Roadmap")
                    st.dataframe(plan["roadmap_df"], hide_index=True, use_container_width=True)
            else:
                st.info("Upload a PDF or DOCX resume and click **Analyze Resume** to generate your personalized roadmap.")

        # --------------------------------------------------
        # TAB 3: RESUME–JOB MATCHING & RECOMMENDATIONS
        # --------------------------------------------------
        with tab_match:
            st.subheader("Resume–Job Matching & Recommendations (Sparse TF-IDF KNN)")
            st.caption(
                "Reuses the project's from-scratch TF-IDF + cosine-similarity KNN with sparse matrix operations. "
                "No live API requests are triggered during matching."
            )
            if not st.session_state.get("resume_text"):
                st.info("Upload and analyze your resume in Tab 2 first to unlock job recommendations.")
            elif live_jobs.empty and historical is None:
                st.warning("No job datasets are available yet. Refresh Live Jobs or load the historical CSV in the sidebar.")
            else:
                mc1, mc2, mc3 = st.columns(3)
                source_mode = mc1.selectbox(
                    "Job source",
                    ["Both", "Live only", "Historical only"],
                    index=0,
                    key="rm_source",
                )
                match_role = mc2.selectbox(
                    "Target role focus",
                    [target_role] + [r for r in CORE_ROLES if r != target_role] + ["Any"],
                    index=0,
                    key="rm_role",
                )
                top_k = mc3.number_input("Top recommendations (K)", min_value=1, max_value=15, value=5, key="rm_k")

                effective_role = "" if match_role == "Any" else match_role
                cache_sig = (
                    st.session_state.get("resume_name", ""),
                    len(st.session_state.get("resume_text", "")),
                    source_mode,
                    effective_role,
                    int(top_k),
                    len(live_jobs),
                    len(historical) if historical is not None else 0,
                )

                run_match = st.button("Recommend Matching Jobs")
                cached_match = st.session_state.get("resume_match_cache")

                if run_match or (cached_match and cached_match[0] == cache_sig):
                    if run_match or not cached_match or cached_match[0] != cache_sig:
                        with st.spinner("Computing sparse TF-IDF similarity..."):
                            matches = matching_jobs(
                                st.session_state.resume_text,
                                live_jobs,
                                historical_jobs=historical,
                                k=int(top_k),
                                target_role=effective_role,
                                source_mode=source_mode,
                                extracted_skills=st.session_state.get("resume_skills"),
                            )
                        st.session_state.resume_match_cache = (cache_sig, matches)
                    else:
                        matches = cached_match[1]

                    if matches.empty:
                        st.warning("No matching jobs found for the selected source and filters.")
                    else:
                        display_cols = [
                            c for c in (
                                "source", "job_title", "company", "location",
                                "match_score", "matched_skills", "missing_skills",
                                "match_reason", "url",
                            )
                            if c in matches.columns
                        ]
                        st.dataframe(
                            matches[display_cols],
                            hide_index=True,
                            use_container_width=True,
                            column_config={
                                "url": st.column_config.LinkColumn("Job Link"),
                                "match_score": st.column_config.NumberColumn("Match Score (%)", format="%.1f%%"),
                                "matched_skills": st.column_config.TextColumn("Matched Skills"),
                                "missing_skills": st.column_config.TextColumn("Other Skills Mentioned"),
                            },
                        )
                        st.caption(
                            "Match score reflects text and skill similarity, not hiring probability. "
                            "Other Skills Mentioned are keywords detected in job postings but absent "
                            "from your resume; they are not verified mandatory requirements."
                        )

        # --------------------------------------------------
        # TAB 4: CAREER ROLE COMPARISON
        # --------------------------------------------------
        with tab_compare:
            st.subheader("Career Role Comparison")
            st.caption(
                "Compares in-demand skills, resume skill overlap, missing skills, available job counts, "
                "historical demand trends, and IQR-validated salary data (shown only when >= 5 valid records exist)."
            )
            selected_roles = st.multiselect(
                "Select career roles to compare",
                CORE_ROLES,
                default=["Data Analyst", "Data Scientist", "Software Engineer"],
                key="rc_roles",
            )
            if not selected_roles:
                st.info("Select at least one role above to compare.")
            else:
                comparison_df, role_trends_df = compare_career_roles(
                    selected_roles,
                    live_jobs,
                    historical_jobs=historical,
                    resume_skills_list=st.session_state.get("resume_skills"),
                )
                st.dataframe(comparison_df, hide_index=True, use_container_width=True)

                rc_col1, rc_col2 = st.columns(2)
                with rc_col1:
                    st.caption("Available Job Counts by Role")
                    counts_chart_df = comparison_df.set_index("Role")[["Live Jobs", "Historical Jobs"]]
                    st.bar_chart(counts_chart_df)
                with rc_col2:
                    st.caption("Dated Postings Trend by Role")
                    if not role_trends_df.empty:
                        st.line_chart(role_trends_df)
                    else:
                        st.info("No dated postings matched the selected roles for a time-series comparison.")

        # --------------------------------------------------
        # TAB 5: EMERGING VS DECLINING SKILLS (Feature 1.2)
        # --------------------------------------------------
        with tab_skill_trends:
            st.subheader("Emerging vs Declining Skills (Trends Within Available Dataset)")
            st.caption(
                "Compares skill demand share (% of unique job postings per period) across recent vs previous periods "
                "so overall job-volume fluctuations do not falsely label a skill as declining."
            )

            st_col1, st_col2, st_col3, st_col4 = st.columns(4)
            st_role = st_col1.selectbox(
                "Role filter",
                ["All"] + CORE_ROLES,
                key="st_role_filter",
            )
            st_loc = st_col2.text_input("Location filter", placeholder="e.g. Berlin, Remote", key="st_loc_filter")
            st_exp = st_col3.selectbox(
                "Experience level",
                ["All"] + list(EXPERIENCE_LEVEL_PATTERNS.keys()),
                key="st_exp_filter",
            )
            st_period_label = st_col4.selectbox(
                "Comparison period mode",
                ["Auto (Best Available)", "Monthly", "Weekly", "Daily"],
                key="st_period_mode",
            )

            st_cfg1, st_cfg2, st_cfg3, st_cfg4 = st.columns(4)
            st_min_mentions = st_cfg1.number_input(
                "Min postings per skill",
                min_value=2,
                max_value=20,
                value=DEFAULT_MIN_SKILL_POSTINGS,
                key="st_min_mentions",
            )
            st_thresh_pct = st_cfg2.number_input(
                "Change threshold (%)",
                min_value=5.0,
                max_value=100.0,
                value=DEFAULT_TREND_CHANGE_PCT,
                step=5.0,
                key="st_thresh_pct",
            )
            st_start_date = st_cfg3.text_input("Start date (YYYY-MM-DD, optional)", value="", key="st_start_dt")
            st_end_date = st_cfg4.text_input("End date (YYYY-MM-DD, optional)", value="", key="st_end_dt")

            period_mode_map = {
                "Auto (Best Available)": "auto",
                "Monthly": "month",
                "Weekly": "week",
                "Daily": "day",
            }

            trend_res = analyze_skill_trends(
                live_jobs,
                historical_jobs=historical,
                period_mode=period_mode_map[st_period_label],
                role_filter="" if st_role == "All" else st_role,
                location_filter=st_loc,
                experience_filter="" if st_exp == "All" else st_exp,
                start_date=st_start_date.strip() or None,
                end_date=st_end_date.strip() or None,
                min_skill_postings=int(st_min_mentions),
                change_threshold_pct=float(st_thresh_pct),
            )

            if trend_res.get("coverage_warning"):
                st.warning(trend_res["coverage_warning"])

            if not trend_res["available"]:
                st.info(trend_res["status_message"])
            else:
                st.info(trend_res["status_message"])
                p_info = trend_res["period_info"]
                tm1, tm2, tm3, tm4 = st.columns(4)
                tm1.markdown(
                    summary_card("Emerging Skills", f"{len(trend_res['emerging_df'])} ↑", "green"),
                    unsafe_allow_html=True,
                )
                tm2.markdown(
                    summary_card("Stable Skills", f"{len(trend_res['stable_df'])}", "slate"),
                    unsafe_allow_html=True,
                )
                tm3.markdown(
                    summary_card("Declining Skills", f"{len(trend_res['declining_df'])} ↓", "rose"),
                    unsafe_allow_html=True,
                )
                tm4.markdown(
                    summary_card("Dated Postings Analyzed", f"{p_info['total_analyzed_jobs']:,}", "slate"),
                    unsafe_allow_html=True,
                )

                ch_col1, ch_col2 = st.columns(2)
                with ch_col1:
                    st.markdown("#### Emerging Skills (Share Increase)")
                    em_df = trend_res["emerging_df"].head(10)
                    if em_df.empty:
                        st.caption("No skills met the Emerging threshold for the selected filters.")
                    else:
                        fig_em, ax_em = plt.subplots(figsize=(6.5, 3.4))
                        fig_em.patch.set_facecolor("white")
                        ax_em.barh(
                            em_df["Skill"][::-1],
                            em_df["Share Change (pp)"][::-1],
                            color=EMERALD,
                            height=0.6,
                        )
                        ax_em.set_xlabel("Demand Share Change (+ percentage points)")
                        style_axes(ax_em, grid_axis="x")
                        st.pyplot(fig_em, use_container_width=True)
                        plt.close(fig_em)

                with ch_col2:
                    st.markdown("#### Declining Skills (Share Decrease)")
                    dec_df = trend_res["declining_df"].head(10)
                    if dec_df.empty:
                        st.caption("No skills met the Declining threshold with sufficient prior coverage.")
                    else:
                        fig_dec, ax_dec = plt.subplots(figsize=(6.5, 3.4))
                        fig_dec.patch.set_facecolor("white")
                        ax_dec.barh(
                            dec_df["Skill"][::-1],
                            dec_df["Share Change (pp)"][::-1],
                            color=ROSE,
                            height=0.6,
                        )
                        ax_dec.set_xlabel("Demand Share Change (- percentage points)")
                        style_axes(ax_dec, grid_axis="x")
                        st.pyplot(fig_dec, use_container_width=True)
                        plt.close(fig_dec)

                timeline_df = trend_res["timeline_df"]
                if not timeline_df.empty:
                    st.markdown("#### Skill Demand Share Over Time (% of Period Postings)")
                    avail_skills = list(timeline_df.columns)
                    chosen_timeline_skills = st.multiselect(
                        "Skills to plot over time",
                        avail_skills,
                        default=avail_skills[:5],
                        key="st_timeline_skills",
                    )
                    if chosen_timeline_skills:
                        st.line_chart(timeline_df[chosen_timeline_skills])

                st.markdown("#### Skill Trend Classification Table (Within Available Dataset)")
                class_filter = st.selectbox(
                    "Filter table by classification",
                    ["All", "Emerging", "Stable", "Declining"],
                    key="st_class_filter",
                )
                table_df = trend_res["trends_df"]
                if class_filter != "All" and not table_df.empty:
                    table_df = table_df[table_df["Trend Classification"] == class_filter]

                display_trend_cols = [
                    "Skill",
                    "Current Demand",
                    "Previous Demand",
                    "Share Change (pp)",
                    "Percentage Change",
                    "Trend Classification",
                    "Skill Postings",
                    "Total Postings Analyzed",
                ]
                st.dataframe(table_df[display_trend_cols], hide_index=True, use_container_width=True)

        # --------------------------------------------------
        # TAB 6: JOB EXPIRY & FRESHNESS TRACKER (Feature 2.2)
        # --------------------------------------------------
        with tab_freshness:
            st.subheader("Job Expiry & Freshness Tracker")
            st.caption(
                "Tracks job posting age and freshness without deleting older jobs. "
                "A stale job is labeled 'Stale / possibly outdated' and preserved for historical analytics; "
                "jobs are only marked 'Expired' when the source explicitly confirms expiry or closure."
            )

            fr_c1, fr_c2, fr_c3, fr_c4 = st.columns(4)
            cfg_fresh = fr_c1.number_input(
                "Fresh threshold (max days)",
                min_value=1,
                max_value=60,
                value=int(st.session_state.get("cfg_fresh_days", DEFAULT_FRESH_DAYS)),
                key="fr_fresh_days",
            )
            cfg_aging = fr_c2.number_input(
                "Aging threshold (max days)",
                min_value=int(cfg_fresh),
                max_value=365,
                value=max(int(cfg_fresh), int(st.session_state.get("cfg_aging_days", DEFAULT_AGING_DAYS))),
                key="fr_aging_days",
            )
            st.session_state.cfg_fresh_days = int(cfg_fresh)
            st.session_state.cfg_aging_days = int(cfg_aging)

            fr_source = fr_c3.selectbox(
                "Job source",
                ["Live only", "Both", "Historical only"],
                index=0,
                key="fr_source_mode",
            )
            fr_cat = fr_c4.selectbox(
                "Freshness category filter",
                ["All", "Fresh", "Aging", "Stale / possibly outdated", "Expired", "Missing / Invalid Date"],
                index=0,
                key="fr_cat_filter",
            )

            fr_s1, fr_s2 = st.columns([2, 1])
            fr_kw = fr_s1.text_input("Filter by job title, company, or location", value="", key="fr_keyword")
            fr_sort_label = fr_s2.selectbox(
                "Sort postings by",
                ["Newest posting first", "Freshness category", "Oldest posting first"],
                index=0,
                key="fr_sort_by",
            )
            sort_map = {
                "Newest posting first": "newest",
                "Freshness category": "freshness",
                "Oldest posting first": "oldest",
            }

            fresh_df, f_sum = evaluate_jobs_freshness(
                live_jobs,
                historical_jobs=historical,
                fresh_days=int(cfg_fresh),
                aging_days=int(cfg_aging),
                source_mode=fr_source,
                freshness_filter=fr_cat,
                keyword=fr_kw,
                sort_by=sort_map[fr_sort_label],
            )

            fm1, fm2, fm3, fm4, fm5 = st.columns(5)
            fm1.metric(f"🟢 Fresh (0–{cfg_fresh}d)", f"{f_sum['Fresh']:,}")
            fm2.metric(f"🟡 Aging ({cfg_fresh + 1}–{cfg_aging}d)", f"{f_sum['Aging']:,}")
            fm3.metric(f"🟠 Stale (>{cfg_aging}d)", f"{f_sum['Stale / possibly outdated']:,}")
            fm4.metric("🔴 Expired (Confirmed)", f"{f_sum['Expired']:,}")
            fm5.metric("⚪ Missing / Invalid Date", f"{f_sum['Missing / Invalid Date']:,}")

            if f_sum.get("undated_historical_omitted", 0) > 0:
                st.caption(
                    f"Note: The default historical CSV has no posting timestamp column. "
                    f"All {f_sum['Missing / Invalid Date']:,} undated historical records are counted under "
                    f"'Missing / Invalid Date', while table display is capped at 1,000 historical rows to keep RAM usage minimal."
                )

            if fresh_df.empty:
                st.info("No postings match the selected freshness filters.")
            else:
                display_fresh = fresh_df[[
                    "job_title", "company", "location", "published_date",
                    "age_days", "freshness_badge", "last_checked", "source", "url",
                ]].rename(columns={
                    "job_title": "Job Title",
                    "company": "Company",
                    "location": "Location",
                    "published_date": "Published Date",
                    "age_days": "Age (Days)",
                    "freshness_badge": "Freshness Category",
                    "last_checked": "Last Checked / Fetched",
                    "source": "Source",
                    "url": "URL",
                })
                st.dataframe(
                    display_fresh,
                    hide_index=True,
                    use_container_width=True,
                    column_config={"URL": st.column_config.LinkColumn("Job Link")},
                )
