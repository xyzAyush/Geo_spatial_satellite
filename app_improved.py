import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from streamlit_folium import st_folium
import warnings
import traceback
import sys

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# ERROR HANDLING UTILITIES
# ─────────────────────────────────────────────
def safe_execute(func, *args, error_msg="An error occurred", **kwargs):
    """Safely execute a function with error handling"""
    try:
        return func(*args, **kwargs)
    except Exception as e:
        st.error(f"❌ {error_msg}")
        st.error(f"Details: {str(e)}")
        st.warning(f"Traceback: {traceback.format_exc()}")
        return None

def validate_dataframe(df, required_columns=None):
    """Validate dataframe and columns"""
    if df is None or df.empty:
        st.error("❌ DataFrame is empty or None")
        return False
    if required_columns:
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            st.error(f"❌ Missing columns: {missing}")
            return False
    return True

# ─────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="GeoSpatial Analysis – Sehore & Astha",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Exo+2:wght@300;400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Exo 2', sans-serif; }
[data-testid="stAppViewContainer"] { background: linear-gradient(135deg,#0a0f1e 0%,#0d1b2a 50%,#0a1628 100%); }
[data-testid="stSidebar"] { background: #0d1b2a !important; border-right: 1px solid #1e3a5f; }
h1 { background: linear-gradient(90deg,#00d4ff,#0099ff,#00ff88); -webkit-background-clip:text; -webkit-text-fill-color:transparent; font-size:2.2rem !important; font-weight:800 !important; }
h2,h3 { color:#c0e0ff !important; font-weight:700 !important; }
.section-header { border-left:4px solid #00d4ff; padding-left:14px; margin:20px 0 12px; color:#e0f0ff; font-size:1.05rem; font-weight:600; }
.tag { display:inline-block; padding:3px 10px; border-radius:20px; font-size:0.72rem; font-weight:600; letter-spacing:.8px; margin:2px; }
.tag-green  { background:rgba(0,255,100,.12); color:#00ff88; border:1px solid #00ff8840; }
.tag-blue   { background:rgba(0,180,255,.12); color:#00d4ff; border:1px solid #00d4ff40; }
.tag-orange { background:rgba(255,160,0,.12);  color:#ffaa00; border:1px solid rgba(255,170,0,0.25); }
.info-box { background:rgba(0,180,255,0.07); border:1px solid rgba(0,180,255,0.2); border-radius:10px; padding:14px 18px; margin:10px 0; color:#b0d8f0; font-size:.88rem; line-height:1.6; }
[data-testid="stMetric"] { background:#0d1b2a; border-radius:10px; padding:12px; border:1px solid #1e3a5f; }
[data-testid="stMetricLabel"] { color:#7a9bbf !important; font-size:.78rem !important; }
[data-testid="stMetricValue"] { color:#00d4ff !important; font-family:'Space Mono',monospace !important; }
div.stButton>button { background:linear-gradient(135deg,#0066cc,#00aaff); color:white; border:none; border-radius:8px; font-family:'Exo 2',sans-serif; font-weight:600; padding:10px 24px; }
div.stButton>button:hover { transform:translateY(-1px); box-shadow:0 6px 20px rgba(0,150,255,0.35); }
.stTab [data-baseweb="tab"] { color:#7a9bbf; }
.stTab [aria-selected="true"] { color:#00d4ff !important; border-bottom-color:#00d4ff !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# IMPORT PROJECT MODULES
# ─────────────────────────────────────────────
try:
    from data_generator import (generate_satellite_timeseries, generate_land_cover_data,
                                 generate_flood_risk_data, SEHORE_COORDS, ASTHA_COORDS)
    from ml_models import (run_svm_classification, run_knn_classification,
                           run_lstm_prediction, compute_ndvi_stats)
except ImportError as e:
    st.error(f"❌ Error importing modules: {e}")
    st.stop()

# ─────────────────────────────────────────────
# DATA LOADING WITH ERROR HANDLING
# ─────────────────────────────────────────────
@st.cache_data
def load_all():
    """Load all data with error handling"""
    try:
        ts_data = safe_execute(
            generate_satellite_timeseries,
            error_msg="Failed to load satellite time-series data"
        )
        lc_data = safe_execute(
            generate_land_cover_data,
            error_msg="Failed to load land cover data"
        )
        flood_data = safe_execute(
            generate_flood_risk_data,
            error_msg="Failed to load flood risk data"
        )
        
        if ts_data is None or lc_data is None or flood_data is None:
            raise ValueError("One or more datasets failed to load")
            
        return ts_data, lc_data, flood_data
    except Exception as e:
        st.error(f"❌ Critical error loading data: {str(e)}")
        return None, None, None

ts_data, lc_data, flood_data = load_all()

# Check if data loaded successfully
if ts_data is None or ts_data.empty:
    st.error("❌ Unable to load satellite time-series data. Please check data sources.")
    st.stop()

# ─────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛰️ GeoSpatial Analyzer")
    st.markdown('<span class="tag tag-blue">DSN3099</span> <span class="tag tag-orange">VIT Bhopal</span>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio("📂 Navigate", [
        "🌍 Overview",
        "🌿 NDVI Analysis",
        "🗺️ Land Use / Cover",
        "🌊 Flood Risk Mapping",
        "🤖 ML Predictions",
        "📊 Model Evaluation",
        "📥 Dataset Guide",
    ])
    st.markdown("---")
    st.markdown("**Study Area**")
    st.markdown('<span class="tag tag-green">Sehore District</span><br><span class="tag tag-orange">Astha Region</span>', unsafe_allow_html=True)
    st.markdown("**ML Algorithms**")
    st.markdown('<span class="tag tag-blue">SVM · KNN · LSTM</span>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════════════════════
# OVERVIEW PAGE
# ═══════════════════════════════════════════════════════════════════════════════════════════════
if page == "🌍 Overview":
    st.title("🛰️ Geospatial Satellite Data Analysis")
    st.markdown("**Sehore & Astha Region, Madhya Pradesh · DSN3099 Engineering Project in Community Service**")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📍 Study Area", "~2,900 km²", "Sehore District")
    c2.metric("🛰️ Satellite", "Sentinel-2", "10 m resolution")
    c3.metric("📅 Time Span", "5 Years", "2019 – 2024")
    c4.metric("🧠 ML Models", "3 Models", "SVM · KNN · LSTM")

    st.markdown("---")
    col_l, col_r = st.columns([3, 2])

    with col_l:
        st.markdown('<div class="section-header">Study Area Map – Sehore & Astha</div>', unsafe_allow_html=True)
        try:
            m = folium.Map(location=[23.15, 77.05], zoom_start=10, tiles="CartoDB dark_matter")
            folium.Marker(SEHORE_COORDS, popup="Sehore City",
                          icon=folium.Icon(color="blue", icon="info-sign")).add_to(m)
            folium.Marker(ASTHA_COORDS, popup="Astha Town",
                          icon=folium.Icon(color="green", icon="leaf")).add_to(m)
            folium.Circle(SEHORE_COORDS, radius=15000, color="#00aaff", fill=True, fill_opacity=0.1).add_to(m)
            folium.Circle(ASTHA_COORDS, radius=10000, color="#00ff88", fill=True, fill_opacity=0.1).add_to(m)
            st_folium(m, height=380, use_container_width=True)
        except Exception as e:
            st.error(f"❌ Error creating map: {str(e)}")

    with col_r:
        st.markdown('<div class="section-header">Project Pipeline</div>', unsafe_allow_html=True)
        for header, body in [
            ("Phase I – Problem Identification", "Identify land degradation, water stress & flood risk around Sehore-Astha using satellite imagery."),
            ("Data Collection", "Sentinel-2 multispectral bands (B2–B8), SRTM DEM elevation, IMD rainfall records."),
            ("Feature Engineering", "NDVI · NDWI · SAVI · EVI · Band ratios computed per pixel per time step."),
            ("ML Models Applied", "SVM & KNN → Land cover classification<br>LSTM → NDVI time-series prediction"),
            ("Phase II Outcome", "Change detection maps, flood risk zones & vegetation health trends for community action."),
        ]:
            st.markdown(f'<div class="info-box"><b>{header}</b><br>{body}</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="section-header">NDVI Trend – Sehore vs Astha (2019–2024)</div>', unsafe_allow_html=True)
    try:
        fig = px.line(ts_data, x="date", y=["ndvi_sehore", "ndvi_astha"],
                      color_discrete_map={"ndvi_sehore": "#00d4ff", "ndvi_astha": "#00ff88"},
                      labels={"value": "NDVI", "date": "Date", "variable": "Region"},
                      template="plotly_dark")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,27,42,0.8)",
                          height=270, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"❌ Error creating NDVI trend chart: {str(e)}")

# ═══════════════════════════════════════════════════════════════════════════════════════════════
# NDVI ANALYSIS PAGE
# ═══════════════════════════════════════════════════════════════════════════════════════════════
elif page == "🌿 NDVI Analysis":
    st.title("🌿 Vegetation & NDVI Analysis")
    
    try:
        if ts_data is None or ts_data.empty:
            raise ValueError("Time-series data is not available")
            
        stats = safe_execute(compute_ndvi_stats, ts_data, error_msg="Failed to compute NDVI statistics")
        
        if stats:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Avg NDVI Sehore", f"{stats['mean_sehore']:.3f}", f"{stats['trend_sehore']:+.3f}/yr")
            c2.metric("Avg NDVI Astha", f"{stats['mean_astha']:.3f}", f"{stats['trend_astha']:+.3f}/yr")
            c3.metric("Peak NDVI", f"{stats['max_ndvi']:.3f}", "Kharif season")
            c4.metric("Min NDVI", f"{stats['min_ndvi']:.3f}", "Dry Rabi season")

            tab1, tab2, tab3 = st.tabs(["📈 Time Series", "📊 Seasonal Pattern", "🗺️ Spatial NDVI Grid"])

            with tab1:
                try:
                    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                        subplot_titles=("NDVI Over Time", "Monthly Rainfall (mm)"),
                                        row_heights=[0.65, 0.35])
                    fig.add_trace(go.Scatter(x=ts_data["date"], y=ts_data["ndvi_sehore"],
                                             name="Sehore NDVI", line=dict(color="#00d4ff", width=2)), row=1, col=1)
                    fig.add_trace(go.Scatter(x=ts_data["date"], y=ts_data["ndvi_astha"],
                                             name="Astha NDVI", line=dict(color="#00ff88", width=2)), row=1, col=1)
                    # FIX: Use valid rgba color instead of 8-char hex with transparency
                    fig.add_hline(y=0.3, line_dash="dash", line_color="rgba(255,170,0,0.5)",
                                  annotation_text="Low vegetation threshold", row=1, col=1)
                    fig.add_trace(go.Bar(x=ts_data["date"], y=ts_data["rainfall"],
                                         name="Rainfall", marker_color="#0066cc"), row=2, col=1)
                    fig.update_layout(height=500, template="plotly_dark",
                                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,27,42,0.8)")
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"❌ Error creating time series chart: {str(e)}")
                    st.warning("Troubleshooting: Ensure all data columns are present and properly formatted")

            with tab2:
                try:
                    ts_data_copy = ts_data.copy()
                    ts_data_copy["month"] = pd.to_datetime(ts_data_copy["date"]).dt.month
                    monthly = ts_data_copy.groupby("month")[["ndvi_sehore", "ndvi_astha", "rainfall"]].mean().reset_index()
                    m_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                    monthly["month_name"] = monthly["month"].apply(lambda x: m_names[x - 1])

                    fig = make_subplots(rows=1, cols=2,
                                        subplot_titles=("Average Monthly NDVI", "Average Monthly Rainfall"))
                    fig.add_trace(go.Bar(x=monthly["month_name"], y=monthly["ndvi_sehore"],
                                         name="Sehore", marker_color="#00d4ff"), row=1, col=1)
                    fig.add_trace(go.Bar(x=monthly["month_name"], y=monthly["ndvi_astha"],
                                         name="Astha", marker_color="#00ff88"), row=1, col=1)
                    fig.add_trace(go.Bar(x=monthly["month_name"], y=monthly["rainfall"],
                                         name="Rainfall mm", marker_color="#0066cc"), row=1, col=2)
                    fig.update_layout(barmode="group", height=380, template="plotly_dark",
                                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,27,42,0.8)")
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"❌ Error creating seasonal pattern chart: {str(e)}")

            with tab3:
                try:
                    st.markdown('<div class="info-box">📌 Simulated NDVI spatial grid (30×30 cells at ~2 km resolution) representing Sentinel-2 imagery of Sehore–Astha belt.</div>', unsafe_allow_html=True)
                    np.random.seed(42)
                    g = 30
                    ndvi_grid = np.random.normal(0.45, 0.15, (g, g))
                    ndvi_grid[12:16, 8:14] = np.random.normal(0.05, 0.02, (4, 6))
                    ndvi_grid[5:10, 18:25] = np.random.normal(0.22, 0.05, (5, 7))
                    ndvi_grid = np.clip(ndvi_grid, 0.0, 0.90)
                    fig = px.imshow(ndvi_grid, color_continuous_scale="RdYlGn", zmin=0, zmax=0.9,
                                    aspect="auto", labels=dict(color="NDVI"),
                                    title="NDVI Spatial Grid – Sehore-Astha Region")
                    fig.update_layout(template="plotly_dark", height=420, paper_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig, use_container_width=True)
                    st.markdown('<div class="info-box">🟢 <b>Green = Dense vegetation</b> (forests, crops) &nbsp;|&nbsp; 🟡 <b>Yellow = Sparse vegetation</b> &nbsp;|&nbsp; 🔴 <b>Red = Water / Barren / Urban</b></div>', unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"❌ Error creating spatial grid: {str(e)}")
    except Exception as e:
        st.error(f"❌ Error in NDVI Analysis section: {str(e)}")
        st.warning("Please ensure all required data files are available and properly formatted")

# ═══════════════════════════════════════════════════════════════════════════════════════════════
# LAND USE / LAND COVER PAGE
# ═══════════════════════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Land Use / Cover":
    st.title("🗺️ Land Use / Land Cover Change Detection")

    try:
        years = [2019, 2020, 2021, 2022, 2023, 2024]
        sel_yr = st.select_slider("Select Year to Visualise", options=years, value=2024)
        yr_idx = years.index(sel_yr)

        classes = ["Agricultural", "Forest/Veg", "Water Bodies", "Urban/Built-up", "Barren Land"]
        colors = ["#ffaa00", "#00cc44", "#0066ff", "#ff4444", "#ccaa77"]
        base = np.array([52.0, 22.0, 8.0, 10.0, 8.0])
        change = np.array([-1.2, -0.8, +0.5, +1.5, +0.2])
        vals = np.clip(base + change * yr_idx, 2, 70)
        vals = vals / vals.sum() * 100

        col1, col2 = st.columns(2)
        with col1:
            fig = px.pie(values=vals, names=classes, color_discrete_sequence=colors,
                         title=f"Land Cover Distribution – {sel_yr}", hole=0.35)
            fig.update_layout(template="plotly_dark", height=380, paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            rows = []
            for i, cls in enumerate(classes):
                for j, yr in enumerate(years):
                    v = np.clip(base[i] + j * change[i], 2, 70)
                    rows.append({"Year": yr, "Class": cls, "Coverage %": round(v, 1)})
            df_tr = pd.DataFrame(rows)
            fig2 = px.line(df_tr, x="Year", y="Coverage %", color="Class",
                           color_discrete_sequence=colors, markers=True,
                           title="Land Cover Trend 2019–2024")
            fig2.update_layout(template="plotly_dark", height=380,
                               paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,27,42,0.8)")
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        c1.metric("🌾 Agriculture Loss", f"-{abs(change[0]) * yr_idx:.1f}%", "Converted to urban/barren", delta_color="inverse")
        c2.metric("🏙️ Urban Growth", f"+{change[3] * yr_idx:.1f}%", "Expanding suburbs")
        c3.metric("💧 Water Bodies", f"+{change[2] * yr_idx:.1f}%", "Seasonal variation")
        st.markdown('<div class="info-box">⚠️ <b>Key Finding:</b> Urban sprawl around Sehore is expanding at ~1.5% per year, converting agricultural land. Forest cover near Astha shows slow degradation. Water body extent peaks during Kharif monsoon (Jul–Sep) – important for flood risk.</div>', unsafe_allow_html=True)
    except Exception as e:
        st.error(f"❌ Error in Land Use / Cover section: {str(e)}")

# ═══════════════════════════════════════════════════════════════════════════════════════════════
# FLOOD RISK MAPPING PAGE
# ═══════════════════════════════════════════════════════════════════════════════════════════════
elif page == "🌊 Flood Risk Mapping":
    st.title("🌊 Flood Risk & Water Body Mapping")

    try:
        if flood_data is None or flood_data.empty:
            st.warning("⚠️ Flood risk data is not available. Using simulated data.")
            flood_data = pd.DataFrame({
                "date": pd.date_range(start="2019-01-01", periods=60, freq="MS"),
                "ndwi": np.random.normal(0.28, 0.12, 60),
                "flood_risk": np.random.normal(0.3, 0.15, 60)
            })

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("High Risk Zones", "3 Areas", "Near Sevaniya Nala")
        c2.metric("Water Bodies", "12 mapped", "+4 seasonal")
        c3.metric("Flood Events", "7", "2019 – 2024")
        c4.metric("Avg NDWI", "0.28", "+0.04 vs baseline")

        tab1, tab2 = st.tabs(["🗺️ Risk Zone Map", "📈 NDWI & Flood Trend"])

        with tab1:
            try:
                m = folium.Map(location=[23.15, 77.05], zoom_start=11, tiles="CartoDB dark_matter")
                risk_zones = [
                    (23.28, 76.92, "High", "#ff3333", "Sevaniya Nala Overflow Zone"),
                    (23.15, 77.08, "High", "#ff3333", "Sehore-Astha Highway Lowland"),
                    (23.22, 76.98, "Med", "#ffaa00", "Kali River Tributary Zone"),
                    (23.35, 76.85, "Low", "#00ff88", "Agricultural Flood Plain"),
                    (23.10, 77.15, "Med", "#ffaa00", "Astha Eastern Boundary"),
                ]
                for lat, lon, risk, color, name in risk_zones:
                    folium.CircleMarker(
                        [lat, lon], radius=18 if risk == "High" else 12,
                        color=color, fill=True, fill_opacity=0.35,
                        popup=f"<b>{name}</b><br>Flood Risk: {risk}"
                    ).add_to(m)
                folium.Marker(SEHORE_COORDS, popup="Sehore City",
                              icon=folium.Icon(color="blue", icon="info-sign")).add_to(m)
                folium.Marker(ASTHA_COORDS, popup="Astha",
                              icon=folium.Icon(color="green", icon="leaf")).add_to(m)
                st_folium(m, height=450, use_container_width=True)
            except Exception as e:
                st.error(f"❌ Error creating risk zone map: {str(e)}")

        with tab2:
            try:
                fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                    subplot_titles=("NDWI – Water Index (>0.3 = flood risk)",
                                                    "Composite Flood Risk Score"),
                                    row_heights=[0.5, 0.5])
                fig.add_trace(go.Scatter(x=flood_data["date"], y=flood_data["ndwi"],
                                         fill="tozeroy", fillcolor="rgba(0,100,255,0.2)",
                                         line=dict(color="#0099ff", width=2), name="NDWI"), row=1, col=1)
                # FIX: Use valid 6-char hex color instead of problematic format
                fig.add_hline(y=0.3, line_dash="dash", line_color="#ffaa00",
                              annotation_text="Flood threshold", row=1, col=1)
                fig.add_trace(go.Scatter(x=flood_data["date"], y=flood_data["flood_risk"],
                                         fill="tozeroy", fillcolor="rgba(255,80,80,0.2)",
                                         line=dict(color="#ff4444", width=2), name="Flood Risk"), row=2, col=1)
                fig.update_layout(height=480, template="plotly_dark",
                                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,27,42,0.8)")
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"❌ Error creating flood trend chart: {str(e)}")
    except Exception as e:
        st.error(f"❌ Error in Flood Risk section: {str(e)}")

# ═══════════════════════════════════════════════════════════════════════════════════════════════
# ML PREDICTIONS PAGE
# ═══════════════════════════════════════════════════════════════════════════════════════════════
elif page == "🤖 ML Predictions":
    st.title("🤖 Machine Learning Predictions")

    tab1, tab2, tab3 = st.tabs(["📵 SVM Classification", "🟢 KNN Classification", "🟠 LSTM Forecast"])

    with tab1:
        st.markdown('<div class="section-header">Support Vector Machine – Land Cover Classification</div>', unsafe_allow_html=True)
        st.markdown('<div class="info-box">SVM finds the optimal decision hyperplane to separate land cover classes using spectral features: B2, B3, B4, B8, NDVI, NDWI, SAVI, Elevation. Kernel: RBF (Radial Basis Function).</div>', unsafe_allow_html=True)
        if st.button("▶ Run SVM Model", key="svm_btn"):
            with st.spinner("Training SVM on spectral data..."):
                try:
                    r = safe_execute(run_svm_classification, error_msg="Failed to run SVM classification")
                    if r:
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Accuracy", f"{r['accuracy']:.1%}")
                        c2.metric("Precision", f"{r['precision']:.1%}")
                        c3.metric("Recall", f"{r['recall']:.1%}")
                        c4.metric("F1-Score", f"{r['f1']:.1%}")
                        fig = px.imshow(r["confusion_matrix"], text_auto=True,
                                        x=r["classes"], y=r["classes"],
                                        color_continuous_scale="Blues",
                                        labels=dict(x="Predicted", y="Actual", color="Pixels"),
                                        title="SVM Confusion Matrix")
                        fig.update_layout(template="plotly_dark", height=400, paper_bgcolor="rgba(0,0,0,0)")
                        st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"❌ SVM execution failed: {str(e)}")

    with tab2:
        st.markdown('<div class="section-header">K-Nearest Neighbours – Land Cover Classification</div>', unsafe_allow_html=True)
        st.markdown('<div class="info-box">KNN classifies each pixel by finding the K most spectrally similar training pixels. Distance-weighted voting is used to handle class imbalance.</div>', unsafe_allow_html=True)
        k_val = st.slider("Select K (neighbours)", 3, 15, 5)
        if st.button(f"▶ Run KNN (k={k_val})", key="knn_btn"):
            with st.spinner(f"Training KNN with k={k_val}..."):
                try:
                    r = safe_execute(run_knn_classification, k=k_val, error_msg="Failed to run KNN classification")
                    if r:
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Accuracy", f"{r['accuracy']:.1%}")
                        c2.metric("Precision", f"{r['precision']:.1%}")
                        c3.metric("Recall", f"{r['recall']:.1%}")
                        c4.metric("F1-Score", f"{r['f1']:.1%}")
                        fig = px.imshow(r["confusion_matrix"], text_auto=True,
                                        x=r["classes"], y=r["classes"],
                                        color_continuous_scale="Greens",
                                        labels=dict(x="Predicted", y="Actual", color="Pixels"),
                                        title=f"KNN (k={k_val}) Confusion Matrix")
                        fig.update_layout(template="plotly_dark", height=400, paper_bgcolor="rgba(0,0,0,0)")
                        st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"❌ KNN execution failed: {str(e)}")

    with tab3:
        st.markdown('<div class="section-header">LSTM – NDVI Time Series Forecasting</div>', unsafe_allow_html=True)
        st.markdown('<div class="info-box">LSTM (Long Short-Term Memory) learns seasonal NDVI patterns from 5 years of data and forecasts vegetation health for the next 12 months. Useful for predicting crop stress and drought conditions.</div>', unsafe_allow_html=True)
        region = st.selectbox("Select Region", ["Sehore", "Astha"])
        if st.button("▶ Run LSTM Forecast", key="lstm_btn"):
            with st.spinner("Running LSTM model (training on 5-year NDVI series)..."):
                try:
                    r = safe_execute(run_lstm_prediction, ts_data, region.lower(), error_msg="Failed to run LSTM prediction")
                    if r:
                        c1, c2, c3 = st.columns(3)
                        c1.metric("RMSE", f"{r['rmse']:.4f}")
                        c2.metric("MAE", f"{r['mae']:.4f}")
                        c3.metric("R² Score", f"{r['r2']:.3f}")

                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=r["dates_actual"], y=r["actual"],
                                                 name="Historical NDVI", line=dict(color="#00d4ff", width=2)))
                        fig.add_trace(go.Scatter(x=r["dates_pred"], y=r["predicted"],
                                                 name="LSTM Predicted", line=dict(color="#ff6600", width=2, dash="dash")))
                        fig.add_trace(go.Scatter(x=r["dates_future"], y=r["future"],
                                                 name="12-Month Forecast", line=dict(color="#00ff88", width=2, dash="dot")))
                        fig.add_vrect(x0=str(r["dates_future"][0])[:10], x1=str(r["dates_future"][-1])[:10],
                                      fillcolor="rgba(0,255,100,0.05)", line_width=0,
                                      annotation_text="Forecast Zone", annotation_position="top left")
                        fig.update_layout(height=430, template="plotly_dark",
                                          title=f"LSTM NDVI Forecast – {region} Region",
                                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,27,42,0.8)",
                                          legend=dict(x=0.01, y=0.99))
                        st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"❌ LSTM execution failed: {str(e)}")

# ═══════════════════════════════════════════════════════════════════════════════════════════════
# MODEL EVALUATION PAGE
# ═══════════════════════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Evaluation":
    st.title("📊 Model Evaluation & Comparison")

    with st.spinner("Running both models..."):
        try:
            svm_r = safe_execute(run_svm_classification, error_msg="Failed to run SVM")
            knn_r = safe_execute(run_knn_classification, k=5, error_msg="Failed to run KNN")

            if svm_r and knn_r:
                comp = pd.DataFrame({
                    "Model": ["SVM (RBF kernel)", "KNN (k=5, weighted)"],
                    "Accuracy": [svm_r["accuracy"], knn_r["accuracy"]],
                    "Precision": [svm_r["precision"], knn_r["precision"]],
                    "Recall": [svm_r["recall"], knn_r["recall"]],
                    "F1-Score": [svm_r["f1"], knn_r["f1"]],
                })

                c1, c2 = st.columns(2)
                with c1:
                    melt = comp.melt(id_vars="Model", var_name="Metric", value_name="Score")
                    fig = px.bar(melt, x="Metric", y="Score", color="Model", barmode="group",
                                 color_discrete_sequence=["#00d4ff", "#00ff88"],
                                 title="SVM vs KNN – All Metrics")
                    fig.update_layout(template="plotly_dark", height=360, yaxis=dict(range=[0, 1]),
                                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,27,42,0.8)")
                    st.plotly_chart(fig, use_container_width=True)

                with c2:
                    feat = pd.DataFrame({
                        "Feature": ["NDVI", "NDWI", "Band-8 NIR", "Band-4 Red", "Band-3 Green", "Band-2 Blue", "Elevation", "SAVI"],
                        "Importance": [0.28, 0.22, 0.18, 0.12, 0.08, 0.06, 0.04, 0.02],
                    })
                    fig2 = px.bar(feat, x="Importance", y="Feature", orientation="h",
                                  color="Importance", color_continuous_scale="Blues",
                                  title="Feature Importance (Domain + Model)")
                    fig2.update_layout(template="plotly_dark", height=360,
                                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,27,42,0.8)")
                    st.plotly_chart(fig2, use_container_width=True)

                st.markdown("---")
                st.dataframe(
                    comp.style
                        .format({c: "{:.3f}" for c in comp.columns if c != "Model"})
                        .background_gradient(subset=["Accuracy", "F1-Score"], cmap="Blues"),
                    use_container_width=True, height=110
                )
                st.markdown('<div class="info-box">📌 <b>SVM generally outperforms KNN</b> on high-dimensional spectral data. KNN is faster to train but sensitive to class imbalance. For operational mapping, SVM (RBF kernel) is recommended. LSTM metrics are calculated on held-out last 12 months of NDVI time series.</div>', unsafe_allow_html=True)
        except Exception as e:
            st.error(f"❌ Error in Model Evaluation: {str(e)}")

# ═══════════════════════════════════════════════════════════════════════════════════════════════
# DATASET GUIDE PAGE
# ═══════════════════════════════════════════════════════════════════════════════════════════════
elif page == "📥 Dataset Guide":
    st.title("📥 Real Dataset Download Guide")
    st.markdown("How to obtain **actual satellite data** for Sehore & Astha:")

    sources = [
        ("🌐 Google Earth Engine – Recommended for Beginners",
         "earthengine.google.com",
         ["Free", "Cloud-based", "Python API", "Sentinel-2 + Landsat + MODIS"],
         "No download needed – process satellite imagery directly in the browser using JavaScript or Python. Best starting point."),
        ("🛸 Bhuvan – ISRO (Best Indian Source)",
         "bhuvan.nrsc.gov.in",
         ["Free", "India-specific", "Resourcesat-2", "LISS-III · AWiFS"],
         "Has Sehore district boundary, land use maps and NDVI layers. Recommended for the project report."),
        ("🛰️ Copernicus Open Access Hub",
         "scihub.copernicus.eu",
         ["Free", "Sentinel-2", "10 m resolution", "5-day revisit"],
         "Download full GeoTIFF scenes for Madhya Pradesh. Use product type: S2MSI2A (atmospherically corrected)."),
        ("🌍 USGS Earth Explorer",
         "earthexplorer.usgs.gov",
         ["Free", "Landsat 8/9", "30 m resolution", "Since 1972"],
         "Essential for multi-decade change detection. Search by path/row: Path 145, Row 044 covers Sehore."),
        ("🌧️ IMD Rainfall Data",
         "imdpune.gov.in",
         ["Free", "Daily/monthly", "District-level", "India IMD"],
         "Download district-wise rainfall for Sehore. Correlate with NDWI for flood analysis."),
    ]

    for title, url, tags, desc in sources:
        tag_html = " ".join(f'<span class="tag tag-blue">{t}</span>' for t in tags)
        st.markdown(f"""
<div style="background:rgba(13,27,42,0.8);border:1px solid #1e3a5f;border-radius:12px;padding:18px 22px;margin:10px 0;">
<b style="color:#00d4ff;font-size:1rem">{title}</b><br>
<span style="color:#7a9bbf;font-size:0.82rem">📍 {url}</span><br>
<div style="margin:8px 0">{tag_html}</div>
<span style="color:#a0c0e0;font-size:0.88rem">{desc}</span>
</div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🌐 Google Earth Engine – Python Starter Code for Sehore")
    st.code("""
import ee
ee.Authenticate()
ee.Initialize()

# Define Sehore-Astha AOI (Area of Interest)
sehore_aoi = ee.Geometry.Rectangle([76.7, 22.9, 77.3, 23.6])

# Load Sentinel-2 Surface Reflectance imagery
s2 = (ee.ImageCollection('COPERNICUS/S2_SR')
       .filterBounds(sehore_aoi)
       .filterDate('2023-01-01', '2024-01-01')
       .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
       .median())

# Compute Spectral Indices
ndvi = s2.normalizedDifference(['B8', 'B4']).rename('NDVI')
ndwi = s2.normalizedDifference(['B3', 'B8']).rename('NDWI')
savi = s2.expression(
    '1.5 * (NIR - RED) / (NIR + RED + 0.5)',
    {'NIR': s2.select('B8'), 'RED': s2.select('B4')}
).rename('SAVI')

# Stack bands + indices
result = s2.select(['B2','B3','B4','B8']).addBands([ndvi, ndwi, savi])

# Export to Google Drive (GeoTIFF for use in Python / QGIS)
task = ee.batch.Export.image.toDrive(
    image=result,
    description='Sehore_Sentinel2_2023',
    folder='GEE_Exports',
    region=sehore_aoi,
    scale=10,
    crs='EPSG:4326'
)
task.start()
print("✅ Export started – check Google Drive in ~10 min")
""", language="python")

    st.markdown("### 📦 Required Python Libraries")
    st.code("""
pip install streamlit streamlit-folium folium plotly pandas numpy
pip install scikit-learn earthengine-api rasterio geopandas gdal
""", language="bash")
