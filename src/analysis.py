import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from datetime import datetime

# Configuración global de gráficos
plt.style.use('default')
sns.set_theme(style="whitegrid", palette="husl")
plt.rcParams["figure.figsize"] = (12, 8)
plt.rcParams['font.size'] = 12

# Crear directorio de salida si no existe
output_dir = "outputs"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)


def load_processed_data(processed_data_path: str) -> pd.DataFrame:
    """
    Carga los datos procesados para análisis.
    
    Args:
        processed_data_path (str): Ruta al archivo CSV procesado
        
    Returns:
        pd.DataFrame: DataFrame con datos procesados
    """
    try:
        df = pd.read_csv(processed_data_path, parse_dates=['timestamp'])
        print(f"Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")
        print(f"Período: {df['timestamp'].min()} a {df['timestamp'].max()}")
        return df
    except Exception as e:
        print(f"Error cargando datos procesados: {e}")
        return None


def basic_stats(df: pd.DataFrame):
    """
    Imprime estadísticas básicas de generación y clima.
    """
    print("\n--- ESTADÍSTICAS BÁSICAS ---")
    
    # Estadísticas de generación
    gen_stats = df[['dc_power_kw', 'ac_power_kw', 'conversion_efficiency']].describe()
    print("\nEstadísticas de Generación:")
    print(gen_stats)
    
    # Estadísticas meteorológicas
    weather_stats = df[['ambient_temp_c', 'module_temp_c', 'irradiation_kw_m2']].describe()
    print("\nEstadísticas Meteorológicas:")
    print(weather_stats)
    
    # Estadísticas por inversor
    if 'inverter_id' in df.columns:
        inverter_stats = df.groupby('inverter_id').agg({
            'dc_power_kw': ['mean', 'max', 'std'],
            'ac_power_kw': ['mean', 'max', 'std'],
            'conversion_efficiency': ['mean', 'max', 'min']
        }).round(2)
        print("\nEstadísticas por Inversor:")
        print(inverter_stats)


def correlation_analysis(df: pd.DataFrame):
    """
    Calcula correlaciones entre variables numéricas y guarda un heatmap.
    """
    print("\n--- ANÁLISIS DE CORRELACIÓN ---")
    
    # Seleccionar columnas numéricas
    numeric_cols = ['dc_power_kw', 'ac_power_kw', 'conversion_efficiency', 
                   'ambient_temp_c', 'module_temp_c', 'irradiation_kw_m2']
    
    # Filtrar columnas existentes
    numeric_cols = [col for col in numeric_cols if col in df.columns]
    
    if not numeric_cols:
        print("No hay columnas numéricas para analizar correlaciones")
        return
    
    # Calcular matriz de correlación
    corr = df[numeric_cols].corr()
    
    print("Matriz de correlación:")
    print(corr.round(2))
    
    # Crear heatmap
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, cmap="RdBu_r", center=0, 
                square=True, mask=mask, fmt=".2f", 
                cbar_kws={"shrink": .8})
    plt.title("Matriz de Correlación entre Variables", fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "correlation_heatmap.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Correlaciones específicas de interés
    if 'irradiation_kw_m2' in df.columns and 'dc_power_kw' in df.columns:
        r_value = df['irradiation_kw_m2'].corr(df['dc_power_kw'])
        print(f"\nCorrelación entre irradiancia y potencia DC: {r_value:.3f}")
    
    if 'module_temp_c' in df.columns and 'conversion_efficiency' in df.columns:
        r_value = df['module_temp_c'].corr(df['conversion_efficiency'])
        print(f"Correlación entre temperatura módulo y eficiencia: {r_value:.3f}")


def time_series_plot(df: pd.DataFrame, column: str, agg_method: str = 'mean'):
    """
    Grafica una serie temporal de una variable seleccionada.
    
    Args:
        df (pd.DataFrame): DataFrame con datos
        column (str): Columna a graficar
        agg_method (str): Método de agregación ('mean', 'sum', 'max')
    """
    if column not in df.columns:
        print(f"Advertencia: Columna '{column}' no encontrada en los datos")
        return
    
    # Agrupar por timestamp si es necesario
    if 'inverter_id' in df.columns and column in ['dc_power_kw', 'ac_power_kw', 'conversion_efficiency']:
        if agg_method == 'mean':
            plot_df = df.groupby('timestamp')[column].mean().reset_index()
            title_suffix = ' (Promedio)'
        elif agg_method == 'sum':
            plot_df = df.groupby('timestamp')[column].sum().reset_index()
            title_suffix = ' (Total)'
        elif agg_method == 'max':
            plot_df = df.groupby('timestamp')[column].max().reset_index()
            title_suffix = ' (Máximo)'
    else:
        plot_df = df[['timestamp', column]].drop_duplicates()
        title_suffix = ''
    
    # Crear gráfico
    plt.figure(figsize=(16, 6))
    plt.plot(plot_df['timestamp'], plot_df[column], linewidth=1.5)
    plt.xlabel("Fecha y Hora")
    plt.ylabel(column.replace('_', ' ').title())
    plt.title(f"Serie Temporal: {column.replace('_', ' ').title()}{title_suffix}", fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"time_series_{column}.png"), dpi=150, bbox_inches='tight')
    plt.close()


def scatter_plot(df: pd.DataFrame, x_col: str, y_col: str, hue_col: str = None):
    """
    Grafica un scatter plot entre dos variables.
    
    Args:
        df (pd.DataFrame): DataFrame con datos
        x_col (str): Columna para eje X
        y_col (str): Columna para eje Y
        hue_col (str): Columna para diferenciar por color
    """
    if x_col not in df.columns or y_col not in df.columns:
        print(f"Advertencia: Columnas no encontradas: {x_col} o {y_col}")
        return
    
    plt.figure(figsize=(10, 8))
    
    if hue_col and hue_col in df.columns:
        sns.scatterplot(data=df, x=x_col, y=y_col, hue=hue_col, alpha=0.6, palette="viridis")
    else:
        sns.scatterplot(data=df, x=x_col, y=y_col, alpha=0.6)
    
    plt.xlabel(x_col.replace('_', ' ').title())
    plt.ylabel(y_col.replace('_', ' ').title())
    plt.title(f"{y_col.replace('_', ' ').title()} vs {x_col.replace('_', ' ').title()}", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"scatter_{y_col}_vs_{x_col}.png"), dpi=150, bbox_inches='tight')
    plt.close()


def hourly_analysis(df: pd.DataFrame):
    """
    Analiza y visualiza patrones horarios.
    """
    print("\n--- ANÁLISIS HORARIO ---")
    
    # Extraer hora del día
    df['hour'] = df['timestamp'].dt.hour
    
    # Calcular promedios horarios
    hourly_avg = df.groupby('hour').agg({
        'dc_power_kw': 'mean',
        'ac_power_kw': 'mean',
        'irradiation_kw_m2': 'mean',
        'module_temp_c': 'mean'
    }).reset_index()
    
    print("Promedios horarios:")
    print(hourly_avg.round(2))
    
    # Crear gráfico de patrones horarios
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    variables = ['dc_power_kw', 'ac_power_kw', 'irradiation_kw_m2', 'module_temp_c']
    titles = ['Potencia DC Promedio', 'Potencia AC Promedio', 'Irradiancia Promedio', 'Temperatura Módulo Promedio']
    ylabels = ['kW', 'kW', 'kW/m²', '°C']
    
    for i, (var, title, ylabel) in enumerate(zip(variables, titles, ylabels)):
        if var in df.columns:
            axes[i].plot(hourly_avg['hour'], hourly_avg[var], marker='o', linewidth=2, markersize=6)
            axes[i].set_xlabel('Hora del Día')
            axes[i].set_ylabel(ylabel)
            axes[i].set_title(title)
            axes[i].grid(True, alpha=0.3)
            axes[i].set_xticks(range(0, 24, 2))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "hourly_patterns.png"), dpi=150, bbox_inches='tight')
    plt.close()


def inverter_analysis(df: pd.DataFrame):
    """
    Analiza y compara el rendimiento de los inversores.
    """
    if 'inverter_id' not in df.columns:
        print("Advertencia: No hay datos de inversores para analizar")
        return
    
    print("\n--- ANÁLISIS DE INVERSORES ---")
    
    # Calcular estadísticas por inversor
    inverter_stats = df.groupby('inverter_id').agg({
        'dc_power_kw': ['mean', 'max', 'std'],
        'ac_power_kw': ['mean', 'max', 'std'],
        'conversion_efficiency': ['mean', 'max', 'min', 'std']
    }).round(2)
    
    print("Estadísticas por Inversor:")
    print(inverter_stats)
    
    # Gráfico de eficiencia por inversor
    plt.figure(figsize=(14, 8))
    efficiency_data = df.groupby('inverter_id')['conversion_efficiency'].mean().sort_values(ascending=False)
    efficiency_data.plot(kind='bar', color='teal')
    plt.xlabel('Inversor')
    plt.ylabel('Eficiencia de Conversión (%)')
    plt.title('Eficiencia Promedio por Inversor', fontsize=16)
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "inverter_efficiency.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Boxplot de eficiencia por inversor
    plt.figure(figsize=(14, 8))
    sns.boxplot(data=df, x='inverter_id', y='conversion_efficiency')
    plt.xlabel('Inversor')
    plt.ylabel('Eficiencia de Conversión (%)')
    plt.title('Distribución de Eficiencia por Inversor', fontsize=16)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "inverter_efficiency_boxplot.png"), dpi=150, bbox_inches='tight')
    plt.close()


def run_analysis(processed_data_path: str):
    """
    Ejecuta análisis completo sobre los datos procesados.
    
    Args:
        processed_data_path (str): Ruta al archivo de datos procesados
    """
    print("Cargando datos procesados...")
    df = load_processed_data(processed_data_path)
    
    if df is None:
        print("Error: No se pudieron cargar los datos procesados")
        return
    
    # Estadísticas descriptivas
    basic_stats(df)
    
    # Análisis de correlación
    correlation_analysis(df)
    
    # Series temporales
    time_series_plot(df, "dc_power_kw", agg_method='sum')
    time_series_plot(df, "ac_power_kw", agg_method='sum')
    time_series_plot(df, "irradiation_kw_m2")
    time_series_plot(df, "module_temp_c")
    
    # Scatter plots
    scatter_plot(df, "irradiation_kw_m2", "dc_power_kw")
    scatter_plot(df, "irradiation_kw_m2", "ac_power_kw")
    scatter_plot(df, "module_temp_c", "conversion_efficiency")
    
    # Análisis horario
    hourly_analysis(df)
    
    # Análisis de inversores
    inverter_analysis(df)
    
    print(f"\nAnálisis completado. Gráficos guardados en la carpeta '{output_dir}'")


if __name__ == "__main__":
    # Ruta al archivo de datos procesados
    processed_data_path = "data/processed_solar_data.csv"
    
    # Ejecutar análisis
    run_analysis(processed_data_path)


