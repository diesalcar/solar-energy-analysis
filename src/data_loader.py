import os
from typing import Tuple, Dict, Optional
import pandas as pd
import numpy as np


def _find_timestamp_col(cols) -> Optional[str]:
    candidates = [
        'date_time', 'datetime', 'timestamp', 'date', 'date time', 'time_stamp',
        'dateTime', 'DATE_TIME', 'DATE', 'TIME'
    ]
    lower_to_orig = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower_to_orig:
            return lower_to_orig[cand.lower()]
    for c in cols:
        if 'date' in c.lower() or 'time' in c.lower():
            return c
    return None


def _parse_datetime_series(s: pd.Series, prefer_dayfirst: bool = False) -> pd.Series:
    parsed = pd.to_datetime(s, errors='coerce')
    nat_ratio = parsed.isna().mean() if len(parsed) > 0 else 1.0
    if nat_ratio > 0.1 or prefer_dayfirst:
        parsed_alt = pd.to_datetime(s, errors='coerce', dayfirst=True)
        parsed = parsed.fillna(parsed_alt)
    return parsed


def _ensure_arrow_compatible_timestamp(df: pd.DataFrame, col: str = 'timestamp') -> pd.DataFrame:
    if col not in df.columns:
        return df
    # Convert to datetime (coerce)
    df[col] = pd.to_datetime(df[col], errors='coerce')
    # If tz-aware, remove tz
    if pd.api.types.is_datetime64tz_dtype(df[col].dtype):
        try:
            df[col] = df[col].dt.tz_convert(None)
        except Exception:
            # fallback: cast to naive by removing tz info via astype
            df[col] = df[col].dt.tz_localize(None)
    # Floor to ms and force dtype datetime64[ms]
    df[col] = df[col].dt.floor('ms').astype('datetime64[ms]')
    return df


def to_arrow_safe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Robust conversion to make DataFrame compatible with PyArrow/Streamlit:
     - converts datetime columns to datetime64[ms]
     - converts pd.Timestamp objects within object columns to datetime64[ms]
     - removes timezone if exists
    """
    df = df.copy()

    # Special handling for timestamp column first
    if 'timestamp' in df.columns:
        try:
            # Convert to string first to handle any pd.Timestamp objects
            timestamp_str = df['timestamp'].astype(str)
            # Parse to datetime with coerce errors
            df['timestamp'] = pd.to_datetime(timestamp_str, errors='coerce', utc=True)
            # Remove timezone if present
            if pd.api.types.is_datetime64tz_dtype(df['timestamp'].dtype):
                df['timestamp'] = df['timestamp'].dt.tz_convert(None)
            # Floor to milliseconds and convert to appropriate type
            df['timestamp'] = df['timestamp'].dt.floor('ms').astype('datetime64[ms]')
        except Exception as e:
            print(f"Warning: Error processing timestamp column: {e}")
            # If all else fails, drop the column
            df = df.drop(columns=['timestamp'])

    # 1) Normalize columns that are already datetime (including ns/tz-aware)
    for col in df.select_dtypes(include=['datetime64[ns]', 'datetime64[ns, UTC]']).columns:
        try:
            if pd.api.types.is_datetime64tz_dtype(df[col].dtype):
                df[col] = df[col].dt.tz_convert(None)
            df[col] = df[col].dt.floor('ms').astype('datetime64[ms]')
        except Exception:
            # Try to force conversion via pd.to_datetime
            df[col] = pd.to_datetime(df[col], errors='coerce')
            if pd.api.types.is_datetime64tz_dtype(df[col].dtype):
                df[col] = df[col].dt.tz_convert(None)
            df[col] = df[col].dt.floor('ms').astype('datetime64[ms]')

    # 2) Check object columns for pd.Timestamp objects or parsable strings
    for col in df.columns:
        if df[col].dtype == object and col != 'timestamp':  # Skip timestamp as we already handled it
            try:
                # Check if this column contains timestamp-like data
                sample = df[col].dropna().head(200)
                if sample.empty:
                    continue
                
                # Convert to string first to handle any pd.Timestamp objects
                col_str = df[col].astype(str)
                # Parse to datetime
                parsed = pd.to_datetime(col_str, errors='coerce')
                
                # Check if most values could be parsed
                parsed_ratio = parsed.notna().mean() if len(parsed) > 0 else 0
                if parsed_ratio > 0.6:
                    # Remove timezone if present
                    if pd.api.types.is_datetime64tz_dtype(parsed.dtype):
                        parsed = parsed.dt.tz_convert(None)
                    # Floor to milliseconds and convert to appropriate type
                    df[col] = parsed.dt.floor('ms').astype('datetime64[ms]')
            except Exception:
                # Skip difficult columns
                continue

    # 3) Ensure any remaining datetime64[ns] columns are converted to datetime64[ms]
    for col in df.columns:
        if (pd.api.types.is_datetime64_any_dtype(df[col].dtype) and 
            df[col].dtype != 'datetime64[ms]'):
            try:
                if pd.api.types.is_datetime64tz_dtype(df[col].dtype):
                    df[col] = df[col].dt.tz_convert(None)
                df[col] = df[col].dt.floor('ms').astype('datetime64[ms]')
            except Exception:
                # Final attempt to convert
                df[col] = pd.to_datetime(df[col], errors='coerce')
                if pd.api.types.is_datetime64tz_dtype(df[col].dtype):
                    df[col] = df[col].dt.tz_convert(None)
                df[col] = df[col].dt.floor('ms').astype('datetime64[ms]')

    return df


def load_generation_data(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
        original_cols = list(df.columns)
        df.columns = [c.strip() for c in df.columns]

        ts_col = _find_timestamp_col(original_cols) or _find_timestamp_col(df.columns)
        if ts_col is None:
            raise ValueError("No se encontró columna de fecha/hora en el CSV de generación.")
        ts_col_clean = ts_col.strip()
        ts_col_lower = ts_col_clean.lower()
        actual_ts_col = None
        for c in df.columns:
            if c.lower() == ts_col_lower:
                actual_ts_col = c
                break
        if actual_ts_col is None:
            actual_ts_col = ts_col_clean if ts_col_clean in df.columns else df.columns[0]

        df[actual_ts_col] = _parse_datetime_series(df[actual_ts_col], prefer_dayfirst=True)
        if actual_ts_col != 'timestamp':
            df.rename(columns={actual_ts_col: 'timestamp'}, inplace=True)

        column_mapping = {
            'source_key': 'inverter_id',
            'dc_power': 'dc_power_kw',
            'ac_power': 'ac_power_kw',
            'daily_yield': 'daily_yield_kwh',
            'total_yield': 'total_yield_kwh'
        }
        for k, v in column_mapping.items():
            if k in df.columns:
                df.rename(columns={k: v}, inplace=True)

        numeric_cols = ['dc_power_kw', 'ac_power_kw', 'daily_yield_kwh', 'total_yield_kwh']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        sort_cols = []
        if 'timestamp' in df.columns:
            sort_cols.append('timestamp')
        if 'inverter_id' in df.columns:
            sort_cols.append('inverter_id')
        if sort_cols:
            df.sort_values(sort_cols, inplace=True, na_position='last')
        df.reset_index(drop=True, inplace=True)

        # First timestamp cleanup
        df = _ensure_arrow_compatible_timestamp(df, 'timestamp')

        # Also ensure general compatibility (in case there are pd.Timestamp objects)
        df = to_arrow_safe(df)

        return df

    except Exception as e:
        print(f"Error cargando datos de generación: {e}")
        raise


def load_weather_data(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
        original_cols = list(df.columns)
        df.columns = [c.strip() for c in df.columns]

        ts_col = _find_timestamp_col(original_cols) or _find_timestamp_col(df.columns)
        if ts_col is None:
            raise ValueError("No se encontró columna de fecha/hora en el CSV meteorológico.")
        ts_col_clean = ts_col.strip()
        ts_col_lower = ts_col_clean.lower()
        actual_ts_col = None
        for c in df.columns:
            if c.lower() == ts_col_lower:
                actual_ts_col = c
                break
        if actual_ts_col is None:
            actual_ts_col = ts_col_clean if ts_col_clean in df.columns else df.columns[0]

        df[actual_ts_col] = _parse_datetime_series(df[actual_ts_col], prefer_dayfirst=False)
        if actual_ts_col != 'timestamp':
            df.rename(columns={actual_ts_col: 'timestamp'}, inplace=True)

        column_mapping = {
            'source_key': 'sensor_id',
            'ambient_temperature': 'ambient_temp_c',
            'module_temperature': 'module_temp_c',
            'irradiation': 'irradiation_kw_m2'
        }
        for k, v in column_mapping.items():
            if k in df.columns:
                df.rename(columns={k: v}, inplace=True)

        numeric_cols = ['ambient_temp_c', 'module_temp_c', 'irradiation_kw_m2']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        if 'timestamp' in df.columns:
            df.sort_values('timestamp', inplace=True, na_position='last')
        df.reset_index(drop=True, inplace=True)

        df = _ensure_arrow_compatible_timestamp(df, 'timestamp')
        df = to_arrow_safe(df)

        return df

    except Exception as e:
        print(f"Error cargando datos meteorológicos: {e}")
        raise


def merge_datasets(df_gen: pd.DataFrame, df_wea: pd.DataFrame) -> pd.DataFrame:
    try:
        if df_gen is None or df_wea is None:
            raise ValueError("Se requieren ambos DataFrames para combinar.")
        if 'timestamp' not in df_gen.columns:
            raise ValueError("df_gen no contiene la columna 'timestamp'.")
        if 'timestamp' not in df_wea.columns:
            raise ValueError("df_wea no contiene la columna 'timestamp'.")

        df_gen = _ensure_arrow_compatible_timestamp(df_gen, 'timestamp')
        df_wea = _ensure_arrow_compatible_timestamp(df_wea, 'timestamp')

        df_merged = pd.merge_asof(
            df_gen.sort_values('timestamp'),
            df_wea.sort_values('timestamp'),
            on='timestamp',
            direction='nearest',
            tolerance=pd.Timedelta('15min')
        )

        if 'ac_power_kw' in df_merged.columns and 'dc_power_kw' in df_merged.columns:
            df_merged['conversion_efficiency'] = np.where(
                (df_merged['dc_power_kw'].isna()) | (df_merged['dc_power_kw'] == 0),
                np.nan,
                (df_merged['ac_power_kw'] / df_merged['dc_power_kw']) * 100
            )
            df_merged['conversion_efficiency'].replace([np.inf, -np.inf], np.nan, inplace=True)
        else:
            df_merged['conversion_efficiency'] = np.nan

        if 'timestamp' in df_merged.columns:
            df_merged = _ensure_arrow_compatible_timestamp(df_merged, 'timestamp')
            df_merged['hour'] = df_merged['timestamp'].dt.hour
            df_merged['date'] = df_merged['timestamp'].dt.date
            df_merged['day_part'] = pd.cut(
                df_merged['hour'],
                bins=[0, 6, 12, 18, 24],
                labels=['Madrugada', 'Mañana', 'Tarde', 'Noche'],
                right=False
            )
        else:
            df_merged['hour'] = np.nan
            df_merged['date'] = np.nan
            df_merged['day_part'] = np.nan

        # Final aggressive cleanup to resolve any pd.Timestamp in object columns
        df_merged = to_arrow_safe(df_merged)

        return df_merged

    except Exception as e:
        print(f"Error combinando datasets: {e}")
        raise


def calculate_metrics(df: pd.DataFrame) -> Dict:
    metrics: Dict = {}
    metrics['total_dc_generation'] = float(df['dc_power_kw'].sum()) if 'dc_power_kw' in df.columns else 0.0
    metrics['total_ac_generation'] = float(df['ac_power_kw'].sum()) if 'ac_power_kw' in df.columns else 0.0
    metrics['avg_efficiency'] = float(df['conversion_efficiency'].mean()) if 'conversion_efficiency' in df.columns else float('nan')

    if 'inverter_id' in df.columns:
        try:
            inverter_metrics = df.groupby('inverter_id').agg({
                'dc_power_kw': 'mean' if 'dc_power_kw' in df.columns else (lambda x: np.nan),
                'ac_power_kw': 'mean' if 'ac_power_kw' in df.columns else (lambda x: np.nan),
                'conversion_efficiency': 'mean' if 'conversion_efficiency' in df.columns else (lambda x: np.nan)
            }).round(2)
        except Exception:
            inverter_metrics = pd.DataFrame()
        metrics['inverter_stats'] = inverter_metrics
    else:
        metrics['inverter_stats'] = pd.DataFrame()

    if 'hour' in df.columns:
        try:
            hourly_stats = df.groupby('hour').agg({
                'dc_power_kw': 'mean' if 'dc_power_kw' in df.columns else (lambda x: np.nan),
                'ac_power_kw': 'mean' if 'ac_power_kw' in df.columns else (lambda x: np.nan),
                'irradiation_kw_m2': 'mean' if 'irradiation_kw_m2' in df.columns else (lambda x: np.nan)
            }).round(2)
        except Exception:
            hourly_stats = pd.DataFrame()
        metrics['hourly_stats'] = hourly_stats
    else:
        metrics['hourly_stats'] = pd.DataFrame()

    return metrics


def load_and_process_data(gen_path: str, wea_path: str) -> Tuple[pd.DataFrame, Dict]:
    print("Cargando datos de generación...")
    df_gen = load_generation_data(gen_path)
    print("Cargando datos meteorológicos...")
    df_wea = load_weather_data(wea_path)
    print("Combinando datasets...")
    df_combined = merge_datasets(df_gen, df_wea)
    print("Calculando métricas...")
    metrics = calculate_metrics(df_combined)
    print("Procesamiento completado exitosamente")
    return df_combined, metrics


if __name__ == "__main__":
    base_dir = "data"
    gen_path = os.path.join(base_dir, "Plant_1_Generation_Data.csv")
    wea_path = os.path.join(base_dir, "Plant_1_Weather_Sensor_Data.csv")
    df, metrics = load_and_process_data(gen_path, wea_path)
    print(f"\nDatos combinados - Dimensiones: {df.shape}")
    if 'timestamp' in df.columns:
        print(f"Período cubierto: {df['timestamp'].min()} a {df['timestamp'].max()}")
    print(f"Número de inversores únicos: {df['inverter_id'].nunique() if 'inverter_id' in df.columns else 0}")
    print(f"\nMétricas clave:")
    print(f"Eficiencia promedio: {metrics['avg_efficiency']:.2f}%")
    print(f"Generación DC total: {metrics['total_dc_generation']:.2f} kWh")
    print(f"Generación AC total: {metrics['total_ac_generation']:.2f} kWh")
    output_path = os.path.join(base_dir, "processed_solar_data.csv")
    df.to_csv(output_path, index=False)
    print(f"\nDatos guardados en: {output_path}")





