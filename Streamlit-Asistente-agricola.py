# asistente_agricola.py
import re
import textwrap
import streamlit as st
import pandas as pd
import requests
from supabase import create_client, Client
from fpdf import FPDF
import numpy as np

import matplotlib
matplotlib.use("Agg")  # backend para entornos sin pantalla (Streamlit)
import matplotlib.pyplot as plt
import tempfile
import os

# ----------------------------------------------------------------
# CONFIGURACIÓN
# ----------------------------------------------------------------
st.set_page_config(
    page_title="🌱 Asistente Agrícola Inteligente",
    page_icon="🌱",
    layout="wide",
)

SUPABASE_URL = "https://lhcrzurllahjeqnwnnge.supabase.co"
SUPABASE_KEY = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImxoY3J6"
    "dXJsbGFoamVxbndubmdlIiwicm9sZSI6InNlcnZpY2Vfcm9sZSIsImlhdCI6MTc2MjYxOTU1NCwi"
    "ZXhwIjoyMDc4MTk1NTU0fQ.ZJUEX9sGqFu9Ic890JPb6GAuTIHElFJ_mMWkwel2e6U"
)

# Mientras pruebas con “Listen for test event”
N8N_WEBHOOK_URL = "http://localhost:5678/webhook-test/agri-assistant"
# Para producción:
# N8N_WEBHOOK_URL = "http://localhost:5678/webhook/agri-assistant"

# ----------------------------------------------------------------
# CONEXIÓN SUPABASE
# ----------------------------------------------------------------
@st.cache_resource
def sb() -> Client:
    return create_client(SUPABASE_URL, SUPABASE_KEY)


def table_df(name: str) -> pd.DataFrame:
    try:
        data = sb().table(name).select("*").execute()
        return pd.DataFrame(data.data) if data and data.data else pd.DataFrame()
    except Exception as e:
        st.error(f"Error leyendo {name}: {e}")
        return pd.DataFrame()


def advisories_df(limit: int = 10) -> pd.DataFrame:
    try:
        res = (
            sb()
            .table("advisories")
            .select("*")
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return pd.DataFrame(res.data) if res and res.data else pd.DataFrame()
    except Exception as e:
        st.error(f"Error consultando advisories: {e}")
        return pd.DataFrame()


def save_record(table: str, payload: dict):
    try:
        sb().table(table).insert(payload).execute()
        st.success("Registro guardado.")
    except Exception as e:
        st.error(f"Error guardando en {table}: {e}")

# ----------------------------------------------------------------
# AYUDAS
# ----------------------------------------------------------------
def trigger_advice(
    plot_id,
    crop_id,
    stage,
    lat,
    lon,
    soil_moisture=None,
    temperature=None,
    humidity=None,
    ph=None,
):
    """Llama al webhook de n8n y convierte los tipos a nativos JSON-serializables."""
    def to_native(v):
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
        return v

    payload = {
        "plot_id": to_native(plot_id),
        "crop_id": to_native(crop_id),
        "stage": stage,
        "lat": to_native(lat),
        "lon": to_native(lon),
        "soil_moisture": to_native(soil_moisture),
        "temperature": to_native(temperature),
        "humidity": to_native(humidity),
        "ph": to_native(ph),
    }

    try:
        r = requests.post(N8N_WEBHOOK_URL, json=payload, timeout=30)
        status = r.status_code
        try:
            data = r.json()
        except Exception:
            data = None
        ok = 200 <= status < 300
        return ok, status, data, r.text
    except Exception as e:
        return False, "N/A", None, str(e)


def to_latin1(s: str) -> str:
    return (str(s or "")).encode("latin-1", "replace").decode("latin-1")


def sanitize_pdf_line(s: str, max_token_len: int = 40) -> str:
    """
    Limpia texto para FPDF.multi_cell:
    - a latin-1
    - quita saltos/tabs
    - colapsa espacios
    - parte tokens largos sin espacios cada N caracteres
    """
    s = to_latin1(s)
    s = s.replace("\t", " ").replace("\r", " ").replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return " "
    out_tokens = []
    for tok in s.split(" "):
        if len(tok) > max_token_len:
            out_tokens.extend(
                textwrap.wrap(
                    tok,
                    max_token_len,
                    break_long_words=True,
                    break_on_hyphens=False,
                )
            )
        else:
            out_tokens.append(tok)
    s = " ".join(out_tokens).strip()
    return s if s else " "


def first_col(df: pd.DataFrame, candidates) -> str | None:
    """Devuelve el primer nombre de columna existente en df de la lista candidates."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def build_season_labels(df: pd.DataFrame, name_col: str) -> pd.Series:
    """Crea etiquetas legibles para campañas: 'Nombre · yyyy-mm-dd → yyyy-mm-dd'."""
    def _fmt(row):
        base = str(row.get(name_col, "")) if pd.notna(row.get(name_col)) else ""
        if not base:
            base = str(row.get("id", ""))[:8] + "…"  # fallback

        # Fechas opcionales si existen
        sdate = (
            str(row.get("start_date", ""))[:10]
            if "start_date" in df.columns and pd.notna(row.get("start_date"))
            else ""
        )
        edate = (
            str(row.get("end_date", ""))[:10]
            if "end_date" in df.columns and pd.notna(row.get("end_date"))
            else ""
        )
        if sdate or edate:
            base += f" · {sdate}"
            if edate:
                base += f" → {edate}"
        return base

    return df.apply(_fmt, axis=1)


def generar_graficos_advisories(adv: pd.DataFrame) -> list[str]:
    """
    Genera gráficos a partir del DataFrame de advisories
    y devuelve una lista de rutas de imágenes PNG temporales.
    """
    rutas: list[str] = []

    if adv.empty:
        return rutas

    # Convertir created_at a datetime si existe
    if "created_at" in adv.columns:
        adv = adv.copy()
        adv["created_at"] = pd.to_datetime(adv["created_at"], errors="coerce")

    # 1) Gráfico de riego recomendado (mm) en el tiempo
    if "irrigation_mm" in adv.columns and "created_at" in adv.columns:
        df_riego = adv.dropna(subset=["created_at", "irrigation_mm"]).sort_values(
            "created_at"
        )
        if not df_riego.empty:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(df_riego["created_at"], df_riego["irrigation_mm"], marker="o")
            ax.set_title("Riego recomendado en el tiempo")
            ax.set_xlabel("Fecha")
            ax.set_ylabel("mm")
            ax.tick_params(axis="x", rotation=45)
            fig.tight_layout()

            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
            fig.savefig(tmp.name, dpi=150)
            plt.close(fig)
            rutas.append(tmp.name)

    # 2) Distribución del nivel de riesgo
    if "risk_level" in adv.columns:
        counts = adv["risk_level"].fillna("sin dato").value_counts()
        if not counts.empty:
            fig, ax = plt.subplots(figsize=(4, 3))
            counts.plot(kind="bar", ax=ax)
            ax.set_title("Distribución del nivel de riesgo")
            ax.set_xlabel("Nivel de riesgo")
            ax.set_ylabel("Nº de recomendaciones")
            fig.tight_layout()

            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
            fig.savefig(tmp.name, dpi=150)
            plt.close(fig)
            rutas.append(tmp.name)

    return rutas

# ----------------------------------------------------------------
# UI
# ----------------------------------------------------------------
st.title("🌾 Asistente Agrícola Inteligente")

tabs = st.tabs(["📊 Dashboard", "🗂️ Mantenedores", "🧾 Reportes"])

# ==================== DASHBOARD ====================
with tabs[0]:
    st.subheader("📈 Estado general")
    plots = table_df("plots")
    crops = table_df("crops")
    seasons = table_df("crop_seasons")

    if plots.empty or crops.empty or seasons.empty:
        st.info("Registra cultivos, lotes y campañas en la pestaña de mantenedores.")
    else:
        plot_sel = st.selectbox("Selecciona un lote", plots["name"])
        plot_row = plots[plots["name"] == plot_sel].iloc[0]
        lat, lon = plot_row["lat"], plot_row["lon"]

        # ----- Campaña asociada con nombre legible -----
        season_name_col = first_col(
            seasons,
            ["name", "season_name", "title", "label", "descripcion", "description"],
        )
        if season_name_col is None:
            season_name_col = "id"  # fallback si no hay columna descriptiva

        season_labels = build_season_labels(seasons, season_name_col)
        season_label_sel = st.selectbox("Campaña asociada", season_labels)
        season_row = seasons.loc[season_labels == season_label_sel].iloc[0]
        season_id = season_row["id"]  # por si luego quieres usarlo

        crop_sel = st.selectbox("Cultivo", crops["name"])
        stage = st.selectbox(
            "Etapa",
            ["germination", "vegetative", "flowering", "fruiting", "harvest"],
        )

        st.markdown("### 🌦️ Datos de sensores simulados")
        soil = st.number_input("Humedad de suelo (%)", 0, 100, 50)
        temp = st.number_input("Temperatura (°C)", 0, 50, 25)
        hum = st.number_input("Humedad ambiental (%)", 0, 100, 80)
        ph = st.number_input("pH", 0.0, 14.0, 6.5, step=0.1)

        if st.button("🚀 Generar recomendación"):
            ok, status, data, raw = trigger_advice(
                plot_row["id"],
                crops[crops["name"] == crop_sel].iloc[0]["id"],
                stage,
                lat,
                lon,
                soil,
                temp,
                hum,
                ph,
            )
            if ok and isinstance(data, dict):
                st.success("✅ Recomendación generada correctamente.")
                analysis = data.get("payload", data)

                c1, c2, c3 = st.columns(3)
                c1.metric("Riego sugerido (mm)", analysis.get("irrigation_mm", "—"))
                c2.metric("Riesgo de enfermedad", analysis.get("disease_risk", "—"))
                c3.metric("Lluvia próximas 24h (mm)", analysis.get("rain_next_24h", "—"))

                if analysis.get("fertilization_advice"):
                    st.info(f"**Fertilización:** {analysis['fertilization_advice']}")
                if analysis.get("ph_advice"):
                    st.warning(f"**pH:** {analysis['ph_advice']}")

                with st.expander("Ver JSON completo del análisis"):
                    st.json(data)
            else:
                st.error(f"❌ Error del webhook: status={status}")
                st.code(raw or "(sin cuerpo)")

    st.markdown("---")
    st.subheader("📌 Recomendaciones recientes")

    adv = advisories_df(10)
    if adv.empty:
        st.info("No hay recomendaciones registradas aún.")
    else:
        st.dataframe(adv, use_container_width=True)

# ==================== MANTENEDORES ====================
with tabs[1]:
    sub = st.tabs(["🌾 Cultivos", "🗺️ Lotes", "📟 Sensores"])

    # Cultivos
    with sub[0]:
        st.subheader("🌾 Cultivos")
        df = table_df("crops")
        st.dataframe(df, use_container_width=True)
        with st.form("nuevo_cultivo"):
            st.text_input("Nombre", key="c_name")
            st.text_input("Nombre científico", key="c_sci")
            st.number_input("Ciclo (días)", 0, 400, 120, key="c_ciclo")
            st.form_submit_button(
                "Agregar",
                on_click=lambda: save_record(
                    "crops",
                    {
                        "name": st.session_state.c_name,
                        "scientific_name": st.session_state.c_sci,
                        "cycle_days": st.session_state.c_ciclo,
                    },
                ),
            )

    # Lotes
    with sub[1]:
        st.subheader("🗺️ Lotes")
        df = table_df("plots")
        st.dataframe(df, use_container_width=True)
        with st.form("nuevo_lote"):
            st.text_input("Nombre", key="p_name")
            st.text_input("Propietario", key="p_owner")
            st.number_input("Área (ha)", 0.0, 10000.0, 1.0, key="p_area")
            st.number_input("Latitud", -90.0, 90.0, 0.0, key="p_lat")
            st.number_input("Longitud", -180.0, 180.0, 0.0, key="p_lon")
            st.form_submit_button(
                "Agregar",
                on_click=lambda: save_record(
                    "plots",
                    {
                        "name": st.session_state.p_name,
                        "owner": st.session_state.p_owner,
                        "area_ha": st.session_state.p_area,
                        "lat": st.session_state.p_lat,
                        "lon": st.session_state.p_lon,
                    },
                ),
            )

    # Sensores
    with sub[2]:
        st.subheader("📟 Sensores")
        df = table_df("sensors")
        st.dataframe(df, use_container_width=True)
        with st.form("nuevo_sensor"):
            st.text_input("Código", key="s_cod")
            st.selectbox(
                "Tipo",
                ["soil_moisture", "temperature", "humidity", "ph"],
                key="s_type",
            )
            st.text_input("Unidad", key="s_unit")
            options_plots = table_df("plots")
            st.selectbox(
                "Lote",
                options=options_plots["id"] if not options_plots.empty else [],
                key="s_plot",
            )
            st.form_submit_button(
                "Agregar",
                on_click=lambda: save_record(
                    "sensors",
                    {
                        "device_code": st.session_state.s_cod,
                        "type": st.session_state.s_type,
                        "unit": st.session_state.s_unit,
                        "plot_id": st.session_state.s_plot,
                    },
                ),
            )

# ==================== REPORTES ====================
with tabs[2]:
    st.subheader("📊 Reportes PDF")
    adv = advisories_df(100)

    if st.button("📄 Generar PDF"):
        if adv.empty:
            st.warning("No hay datos para exportar.")
        else:
            # 1) Generar gráficos (rutas de imágenes temporales)
            rutas_graficos = generar_graficos_advisories(adv)

            # 2) Crear PDF
            pdf = FPDF()
            pdf.set_left_margin(15)
            pdf.set_right_margin(15)
            pdf.set_auto_page_break(True, 12)
            pdf.add_page()

            content_w = pdf.w - pdf.l_margin - pdf.r_margin

            # --- Título ---
            pdf.set_font("Arial", "B", 16)
            pdf.set_x(pdf.l_margin)
            pdf.cell(
                content_w,
                10,
                to_latin1("Recomendaciones Agrícolas"),
                ln=True,
                align="C",
            )
            pdf.ln(4)

            # --- Listado de recomendaciones ---
            pdf.set_font("Arial", "", 11)

            for _, r in adv.iterrows():
                created = str(r.get("created_at", "")).replace("T", " ")
                risk = r.get("risk_level", "")
                msg = r.get("message", "")

                line = f"[{created}] ({risk}) {msg}"
                line = sanitize_pdf_line(line)

                pdf.set_x(pdf.l_margin)
                pdf.multi_cell(content_w, 7, line)
                pdf.ln(1)

            # 3) Añadir gráficos en páginas nuevas
            for ruta in rutas_graficos:
                pdf.add_page()
                pdf.set_font("Arial", "B", 14)
                pdf.cell(
                    0,
                    8,
                    to_latin1("Gráfico de análisis"),
                    ln=True,
                    align="C",
                )
                pdf.ln(4)
                pdf.image(ruta, x=pdf.l_margin, w=content_w)

            # 4) Exportar a bytes de forma robusta
            raw_pdf = pdf.output(dest="S")
            if isinstance(raw_pdf, str):
                bytes_pdf = raw_pdf.encode("latin-1")
            else:
                bytes_pdf = bytes(raw_pdf)

            # 5) Limpiar imágenes temporales
            for ruta in rutas_graficos:
                try:
                    os.remove(ruta)
                except OSError:
                    pass

            # 6) Botón de descarga
            st.download_button(
                "Descargar PDF",
                bytes_pdf,
                "recomendaciones_con_graficos.pdf",
                "application/pdf",
            )
