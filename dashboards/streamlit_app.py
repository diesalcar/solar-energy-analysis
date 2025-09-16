import os
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Configuración de la app
st.set_page_config(
    page_title="Dashboard de Análisis de Planta Solar", 
    layout="wide",
    page_icon="☀️"
)

# Título y descripción
st.title("☀️ Dashboard de Análisis de Planta Solar")
st.markdown("""
Análisis integral de datos de generación y condiciones meteorológicas para optimizar el rendimiento de la planta solar.
""")

# Funciones para cargar y procesar datos
@st.cache_data
def load_generation_data(path: str) -> pd.DataFrame:
    """Carga y procesa los datos de generación."""
    try:
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip().str.lower()
        
        # Renombrar columnas para consistencia
        column_mapping = {
            'date_time': 'timestamp',
            'source_key': 'inverter_id',
            'dc_power': 'dc_power_kw',
            'ac_power': 'ac_power_kw',
            'daily_yield': 'daily_yield_kwh',
            'total_yield': 'total_yield_kwh'
        }
        
        # Aplicar renombrado solo a las columnas existentes
        existing_columns = [col for col in column_mapping.keys() if col in df.columns]
        rename_dict = {col: column_mapping[col] for col in existing_columns}
        df.rename(columns=rename_dict, inplace=True)
        
        # Convertir timestamp (formato DD-MM-YYYY)
        df['timestamp'] = pd.to_datetime(df['timestamp'], dayfirst=True, errors='coerce')
        
        # Asegurar tipos de datos correctos
        numeric_cols = ['dc_power_kw', 'ac_power_kw', 'daily_yield_kwh', 'total_yield_kwh']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        return df
    except Exception as e:
        st.error(f"Error cargando datos de generación: {e}")
        return pd.DataFrame()

@st.cache_data
def load_weather_data(path: str) -> pd.DataFrame:
    """Carga y procesa los datos meteorológicos."""
    try:
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip().str.lower()
        
        # Renombrar columnas para consistencia
        column_mapping = {
            'date_time': 'timestamp',
            'source_key': 'sensor_id',
            'ambient_temperature': 'ambient_temp_c',
            'module_temperature': 'module_temp_c',
            'irradiation': 'irradiation_kw_m2'
        }
        
        # Aplicar renombrado solo a las columnas existentes
        existing_columns = [col for col in column_mapping.keys() if col in df.columns]
        rename_dict = {col: column_mapping[col] for col in existing_columns}
        df.rename(columns=rename_dict, inplace=True)
        
        # Convertir timestamp (formato YYYY-MM-DD)
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        
        # Asegurar tipos de datos correctos
        numeric_cols = ['ambient_temp_c', 'module_temp_c', 'irradiation_kw_m2']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        return df
    except Exception as e:
        st.error(f"Error cargando datos meteorológicos: {e}")
        return pd.DataFrame()

@st.cache_data
def merge_and_process_data(gen_df: pd.DataFrame, wea_df: pd.DataFrame) -> pd.DataFrame:
    """Combina y procesa los datos de generación y meteorológicos."""
    try:
        # Verificar que tenemos datos
        if gen_df.empty or wea_df.empty:
            st.error("Uno de los DataFrames está vacío")
            return pd.DataFrame()
        
        # Realizar merge
        df_merged = pd.merge_asof(
            gen_df.sort_values('timestamp'),
            wea_df.sort_values('timestamp'),
            on='timestamp',
            direction='nearest',
            tolerance=pd.Timedelta('15min')
        )
        
        # Calcular métricas derivadas
        if 'dc_power_kw' in df_merged.columns and 'ac_power_kw' in df_merged.columns:
            df_merged['conversion_efficiency'] = (df_merged['ac_power_kw'] / df_merged['dc_power_kw']) * 100
            df_merged['conversion_efficiency'] = df_merged['conversion_efficiency'].replace([np.inf, -np.inf], np.nan)
        
        # Extraer componentes temporales para análisis
        df_merged['hour'] = df_merged['timestamp'].dt.hour
        df_merged['date'] = df_merged['timestamp'].dt.date
        
        # Crear categorías de tiempo (corregido para evitar etiquetas duplicadas)
        df_merged['day_part'] = pd.cut(
            df_merged['hour'],
            bins=[0, 6, 12, 18, 24],
            labels=['Madrugada', 'Mañana', 'Tarde', 'Noche'],
            right=False,
            ordered=False
        )
        
        return df_merged
    except Exception as e:
        st.error(f"Error combinando datos: {e}")
        return pd.DataFrame()

# Funciones de análisis estadístico
def basic_stats(df: pd.DataFrame):
    """Calcula y muestra estadísticas básicas."""
    st.subheader("Estadísticas Descriptivas")
    
    # Seleccionar solo columnas numéricas
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if numeric_cols:
        stats_df = df[numeric_cols].describe().T
        stats_df['skewness'] = df[numeric_cols].skew()
        stats_df['kurtosis'] = df[numeric_cols].kurtosis()
        
        st.dataframe(stats_df.round(2))
    else:
        st.warning("No hay columnas numéricas para calcular estadísticas.")

def correlation_analysis(df: pd.DataFrame):
    """Realiza análisis de correlación y muestra heatmap."""
    st.subheader("Análisis de Correlación")
    
    # Seleccionar solo columnas numéricas
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) > 1:
        # Calcular matriz de correlación
        corr_matrix = df[numeric_cols].corr()
        
        # Crear heatmap con Plotly
        fig = px.imshow(corr_matrix, 
                       text_auto=True, 
                       aspect="auto",
                       color_continuous_scale='RdBu_r',
                       title="Matriz de Correlación")
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Mostrar correlaciones más fuertes
        st.write("Correlaciones más fuertes (|r| > 0.7):")
        strong_corrs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if abs(corr_matrix.iloc[i, j]) > 0.7:
                    strong_corrs.append({
                        'Variable 1': corr_matrix.columns[i],
                        'Variable 2': corr_matrix.columns[j],
                        'Correlación': corr_matrix.iloc[i, j]
                    })
        
        if strong_corrs:
            strong_corrs_df = pd.DataFrame(strong_corrs)
            st.dataframe(strong_corrs_df.sort_values('Correlación', key=abs, ascending=False))
        else:
            st.info("No se encontraron correlaciones fuertes (|r| > 0.7)")
    else:
        st.warning("No hay suficientes columnas numéricas para calcular correlaciones.")

def hourly_analysis(df: pd.DataFrame):
    """Analiza patrones horarios."""
    st.subheader("Análisis de Patrones Horarios")
    
    if 'hour' in df.columns:
        # Calcular promedios horarios
        hourly_avg = df.groupby('hour').agg({
            'dc_power_kw': 'mean',
            'ac_power_kw': 'mean',
            'irradiation_kw_m2': 'mean',
            'module_temp_c': 'mean',
            'conversion_efficiency': 'mean'
        }).reset_index()
        
        # Crear gráficos
        fig = make_subplots(rows=2, cols=2, 
                           subplot_titles=("Potencia DC Promedio", "Potencia AC Promedio", 
                                          "Irradiancia Promedio", "Eficiencia Promedio"))
        
        # Potencia DC
        fig.add_trace(
            go.Scatter(x=hourly_avg['hour'], y=hourly_avg['dc_power_kw'], name="DC Power"),
            row=1, col=1
        )
        
        # Potencia AC
        fig.add_trace(
            go.Scatter(x=hourly_avg['hour'], y=hourly_avg['ac_power_kw'], name="AC Power"),
            row=1, col=2
        )
        
        # Irradiancia
        fig.add_trace(
            go.Scatter(x=hourly_avg['hour'], y=hourly_avg['irradiation_kw_m2'], name="Irradiancia"),
            row=2, col=1
        )
        
        # Eficiencia
        fig.add_trace(
            go.Scatter(x=hourly_avg['hour'], y=hourly_avg['conversion_efficiency'], name="Eficiencia"),
            row=2, col=2
        )
        
        fig.update_layout(height=600, showlegend=False)
        fig.update_xaxes(title_text="Hora del día", tickvals=list(range(0, 24, 2)))
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Mostrar horas pico
        st.write("Horas pico de generación:")
        peak_hours = hourly_avg.nlargest(3, 'ac_power_kw')[['hour', 'ac_power_kw']]
        st.dataframe(peak_hours.round(2))
    else:
        st.warning("No se encuentra la columna 'hour' para el análisis horario.")

def inverter_comparison(df: pd.DataFrame):
    """Compara el rendimiento de los inversores."""
    st.subheader("Comparativa de Inversores")
    
    if 'inverter_id' in df.columns:
        # Calcular métricas por inversor
        inverter_stats = df.groupby('inverter_id').agg({
            'dc_power_kw': ['mean', 'max', 'std'],
            'ac_power_kw': ['mean', 'max', 'std'],
            'conversion_efficiency': ['mean', 'min', 'max', 'std']
        }).round(2)
        
        # Renombrar columnas
        inverter_stats.columns = ['_'.join(col).strip() for col in inverter_stats.columns.values]
        inverter_stats = inverter_stats.reset_index()
        
        # Mostrar tabla
        st.dataframe(inverter_stats)
        
        # Gráfico de eficiencia
        fig = px.box(df, x='inverter_id', y='conversion_efficiency',
                    title="Distribución de Eficiencia por Inversor")
        fig.update_xaxes(title_text="Inversor")
        fig.update_yaxes(title_text="Eficiencia (%)")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No se encuentra la columna 'inverter_id' para comparar inversores.")

def outlier_analysis(df: pd.DataFrame):
    """Identifica y analiza valores atípicos."""
    st.subheader("Análisis de Valores Atípicos")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if numeric_cols:
        # Calcular outliers usando el método IQR
        outlier_results = []
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
            outlier_count = len(outliers)
            outlier_percentage = (outlier_count / len(df)) * 100
            
            outlier_results.append({
                'Variable': col,
                'Outliers': outlier_count,
                'Porcentaje': f"{outlier_percentage:.2f}%",
                'Mínimo': df[col].min(),
                'Máximo': df[col].max()
            })
        
        outlier_df = pd.DataFrame(outlier_results)
        st.dataframe(outlier_df)
        
        # Mostrar gráfico de outliers para algunas variables clave
        key_vars = ['dc_power_kw', 'ac_power_kw', 'conversion_efficiency', 'irradiation_kw_m2']
        key_vars = [var for var in key_vars if var in df.columns]
        
        if key_vars:
            fig = make_subplots(rows=len(key_vars), cols=1, 
                               subplot_titles=[f"Boxplot de {var}" for var in key_vars])
            
            for i, var in enumerate(key_vars, 1):
                fig.add_trace(
                    go.Box(y=df[var], name=var),
                    row=i, col=1
                )
            
            fig.update_layout(height=300 * len(key_vars), showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No hay columnas numéricas para analizar valores atípicos.")

# Rutas absolutas a los archivos
gen_path = r"C:\Users\Usuario\Desktop\Portfolio v1\solar-energy-analysis\data\Plant_1_Generation_Data.csv"
wea_path = r"C:\Users\Usuario\Desktop\Portfolio v1\solar-energy-analysis\data\Plant_1_Weather_Sensor_Data.csv"

# Verificar si los archivos existen
if not os.path.exists(gen_path):
    st.error(f"Archivo de generación no encontrado: {gen_path}")
    st.stop()

if not os.path.exists(wea_path):
    st.error(f"Archivo meteorológico no encontrado: {wea_path}")
    st.stop()

# Cargar y procesar datos
with st.spinner("Cargando y procesando datos..."):
    gen_df = load_generation_data(gen_path)
    wea_df = load_weather_data(wea_path)
    
    # Mostrar información básica de los datos cargados
    st.sidebar.info(f"Datos de generación: {len(gen_df)} filas")
    st.sidebar.info(f"Datos meteorológicos: {len(wea_df)} filas")
    
    df = merge_and_process_data(gen_df, wea_df)

# Verificar si tenemos datos
if df.empty:
    st.error("No se pudieron cargar los datos. Verifique los archivos.")
    st.stop()

# Mostrar información básica del dataset combinado
st.sidebar.success(f"Datos combinados: {len(df)} filas")
st.sidebar.info(f"Período: {df['timestamp'].min().date()} a {df['timestamp'].max().date()}")

# Sidebar con filtros
st.sidebar.header("🔧 Filtros y Controles")

# Seleccionar rango de fechas
min_date = df['timestamp'].min().date()
max_date = df['timestamp'].max().date()

date_range = st.sidebar.date_input(
    "Seleccione rango de fechas:",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if len(date_range) == 2:
    start_date, end_date = date_range
    mask = (df['timestamp'].dt.date >= start_date) & (df['timestamp'].dt.date <= end_date)
    df_filtered = df.loc[mask]
else:
    df_filtered = df

# Selector de inversores
if 'inverter_id' in df_filtered.columns:
    inverter_ids = ['Todos'] + sorted(df_filtered['inverter_id'].unique().tolist())
    selected_inverter = st.sidebar.selectbox("Seleccionar inversor:", inverter_ids)

    if selected_inverter != 'Todos':
        df_filtered = df_filtered[df_filtered['inverter_id'] == selected_inverter]

# Métricas clave en la sidebar
st.sidebar.header("📊 Métricas Clave")

if 'dc_power_kw' in df_filtered.columns and 'ac_power_kw' in df_filtered.columns:
    total_dc = df_filtered['dc_power_kw'].sum()
    total_ac = df_filtered['ac_power_kw'].sum()
    avg_efficiency = df_filtered['conversion_efficiency'].mean() if 'conversion_efficiency' in df_filtered.columns else 0
    
    st.sidebar.metric("Generación DC Total", f"{total_dc:,.0f} kWh")
    st.sidebar.metric("Generación AC Total", f"{total_ac:,.0f} kWh")
    st.sidebar.metric("Eficiencia Promedio", f"{avg_efficiency:.1f}%")

# Pestañas para organizar el dashboard
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📈 Resumen General", "🔍 Análisis por Inversor", "🌤️ Condiciones Meteorológicas", "📊 Análisis Estadístico", "📋 Datos Crudos"])

with tab1:
    st.header("Resumen General del Rendimiento")
    
    # Gráfico de generación de energía a lo largo del tiempo
    if 'timestamp' in df_filtered.columns and 'dc_power_kw' in df_filtered.columns and 'ac_power_kw' in df_filtered.columns:
        # Agrupar por hora para suavizar la visualización (CORREGIDO: usar 'h' en lugar de 'H')
        hourly_data = df_filtered.groupby(pd.Grouper(key='timestamp', freq='1h')).agg({
            'dc_power_kw': 'sum',
            'ac_power_kw': 'sum',
            'irradiation_kw_m2': 'mean'
        }).reset_index()
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        # Añadir trazas de potencia
        fig.add_trace(
            go.Scatter(x=hourly_data['timestamp'], y=hourly_data['dc_power_kw'], 
                      name="Potencia DC", line=dict(color='blue')),
            secondary_y=False,
        )
        
        fig.add_trace(
            go.Scatter(x=hourly_data['timestamp'], y=hourly_data['ac_power_kw'], 
                      name="Potencia AC", line=dict(color='green')),
            secondary_y=False,
        )
        
        # Añadir irradiancia en eje secundario si está disponible
        if 'irradiation_kw_m2' in hourly_data.columns:
            fig.add_trace(
                go.Scatter(x=hourly_data['timestamp'], y=hourly_data['irradiation_kw_m2'], 
                          name="Irradiancia", line=dict(color='orange', dash='dot')),
                secondary_y=True,
            )
        
        # Actualizar diseño
        fig.update_layout(
            title="Generación de Energía e Irradiancia",
            xaxis_title="Fecha y Hora",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        fig.update_yaxes(title_text="Potencia (kW)", secondary_y=False)
        fig.update_yaxes(title_text="Irradiancia (kW/m²)", secondary_y=True)
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Análisis de eficiencia
    if 'conversion_efficiency' in df_filtered.columns:
        col1, col2 = st.columns(2)
        
        with col1:
            # Distribución de eficiencia
            fig = px.histogram(df_filtered, x='conversion_efficiency', 
                              title="Distribución de Eficiencia de Conversión",
                              labels={'conversion_efficiency': 'Eficiencia (%)'})
            fig.update_layout(bargap=0.1)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Eficiencia a lo largo del día
            if 'hour' in df_filtered.columns:
                efficiency_by_hour = df_filtered.groupby('hour')['conversion_efficiency'].mean().reset_index()
                fig = px.line(efficiency_by_hour, x='hour', y='conversion_efficiency',
                             title="Eficiencia Promedio por Hora del Día",
                             labels={'hour': 'Hora del día', 'conversion_efficiency': 'Eficiencia (%)'})
                fig.update_xaxes(tickvals=list(range(0, 24, 2)))
                st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.header("Análisis Detallado por Inversor")
    
    if 'inverter_id' in df_filtered.columns:
        # Estadísticas por inversor
        inverter_stats = df_filtered.groupby('inverter_id').agg({
            'dc_power_kw': ['mean', 'max', 'sum'],
            'ac_power_kw': ['mean', 'max', 'sum'],
            'conversion_efficiency': 'mean'
        }).round(2)
        
        # Renombrar columnas para mejor visualización
        inverter_stats.columns = ['_'.join(col).strip() for col in inverter_stats.columns.values]
        inverter_stats = inverter_stats.reset_index()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Comparativa de Eficiencia")
            fig = px.bar(inverter_stats, x='inverter_id', y='conversion_efficiency_mean',
                        title="Eficiencia Promedio por Inversor",
                        labels={'inverter_id': 'Inversor', 'conversion_efficiency_mean': 'Eficiencia (%)'})
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Generación AC por Inversor")
            fig = px.bar(inverter_stats, x='inverter_id', y='ac_power_kw_sum',
                        title="Energía AC Total Generada por Inversor",
                        labels={'inverter_id': 'Inversor', 'ac_power_kw_sum': 'Energía AC (kWh)'})
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
        
        # Comparativa horaria entre inversores
        st.subheader("Patrones Horarios por Inversor")
        if 'hour' in df_filtered.columns:
            hourly_inverter = df_filtered.groupby(['inverter_id', 'hour']).agg({
                'ac_power_kw': 'mean'
            }).reset_index()
            
            fig = px.line(hourly_inverter, x='hour', y='ac_power_kw', color='inverter_id',
                         title="Potencia AC Promedio por Hora e Inversor",
                         labels={'hour': 'Hora del día', 'ac_power_kw': 'Potencia AC (kW)'})
            fig.update_xaxes(tickvals=list(range(0, 24, 2)))
            st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.header("Análisis de Condiciones Meteorológicas")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if 'ambient_temp_c' in df_filtered.columns and 'module_temp_c' in df_filtered.columns:
            # Agrupar por hora para suavizar (CORREGIDO: usar 'h' en lugar de 'H')
            hourly_weather = df_filtered.groupby(pd.Grouper(key='timestamp', freq='1h')).agg({
                'ambient_temp_c': 'mean',
                'module_temp_c': 'mean',
                'irradiation_kw_m2': 'mean'
            }).reset_index()
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=hourly_weather['timestamp'], y=hourly_weather['ambient_temp_c'],
                                    name='Temperatura Ambiente', line=dict(color='blue')))
            fig.add_trace(go.Scatter(x=hourly_weather['timestamp'], y=hourly_weather['module_temp_c'],
                                    name='Temperatura Módulo', line=dict(color='red')))
            
            fig.update_layout(
                title="Evolución de Temperaturas",
                xaxis_title="Fecha y Hora",
                yaxis_title="Temperatura (°C)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        if 'irradiation_kw_m2' in df_filtered.columns:
            # Distribución de irradiancia
            fig = px.histogram(df_filtered, x='irradiation_kw_m2', 
                              title="Distribución de Irradiancia",
                              labels={'irradiation_kw_m2': 'Irradiancia (kW/m²)'})
            st.plotly_chart(fig, use_container_width=True)
    
    # Relación entre irradiancia y generación
    st.subheader("Relación entre Irradiancia y Generación")
    
    if 'irradiation_kw_m2' in df_filtered.columns and 'ac_power_kw' in df_filtered.columns:
        # Muestrear para no sobrecargar el gráfico
        sample_df = df_filtered.sample(min(1000, len(df_filtered))) if len(df_filtered) > 1000 else df_filtered
        
        fig = px.scatter(sample_df, x='irradiation_kw_m2', y='ac_power_kw',
                        trendline="ols",
                        title="Correlación: Irradiancia vs Potencia AC",
                        labels={'irradiation_kw_m2': 'Irradiancia (kW/m²)', 'ac_power_kw': 'Potencia AC (kW)'})
        
        # Calcular y mostrar coeficiente de correlación
        correlation = sample_df['irradiation_kw_m2'].corr(sample_df['ac_power_kw'])
        st.write(f"Coeficiente de correlación: {correlation:.3f}")
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Efecto de la temperatura en la eficiencia
    if 'module_temp_c' in df_filtered.columns and 'conversion_efficiency' in df_filtered.columns:
        st.subheader("Efecto de la Temperatura en la Eficiencia")
        
        # Muestrear para no sobrecargar el gráfico
        sample_df = df_filtered.sample(min(1000, len(df_filtered))) if len(df_filtered) > 1000 else df_filtered
        
        fig = px.scatter(sample_df, x='module_temp_c', y='conversion_efficiency',
                        trendline="ols",
                        title="Relación: Temperatura del Módulo vs Eficiencia",
                        labels={'module_temp_c': 'Temperatura del Módulo (°C)', 'conversion_efficiency': 'Eficiencia (%)'})
        
        # Calcular y mostrar coeficiente de correlación
        correlation = sample_df['module_temp_c'].corr(sample_df['conversion_efficiency'])
        st.write(f"Coeficiente de correlación: {correlation:.3f}")
        
        st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.header("Análisis Estadístico")
    
    # Ejecutar las funciones de análisis
    basic_stats(df_filtered)
    correlation_analysis(df_filtered)
    hourly_analysis(df_filtered)
    inverter_comparison(df_filtered)
    outlier_analysis(df_filtered)

with tab5:
    st.header("Datos Crudos y Exportación")
    
    # Solución al problema de serialización: convertir timestamp a string
    df_display = df_filtered.copy()
    if 'timestamp' in df_display.columns:
        df_display['timestamp'] = df_display['timestamp'].astype(str)
    
    # Mostrar datos filtrados
    st.dataframe(df_display)
    
    # Opciones de exportación
    st.subheader("Exportar Datos")
    
    csv = df_filtered.to_csv(index=False)
    st.download_button(
        label="Descargar datos como CSV",
        data=csv,
        file_name="solar_plant_data.csv",
        mime="text/csv",
    )
    
    # Mostrar estadísticas básicas
    st.subheader("Estadísticas Descriptivas")
    st.write(df_filtered.describe())

# Información adicional en el footer
st.markdown("---")
st.markdown("""
**Notas:**
- Los datos muestran mediciones cada 15 minutos de la planta solar.
- La eficiencia de conversión se calcula como (AC_POWER / DC_POWER) * 100.
- Los períodos de inactividad (noche) muestran valores cero en generación.
""")

