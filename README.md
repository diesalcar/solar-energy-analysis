# ☀️ Solar Energy Analysis Dashboard

Dashboard interactivo para el análisis de datos de generación y condiciones meteorológicas de plantas fotovoltaicas, diseñado para optimizar el rendimiento y facilitar la toma de decisiones.

## 📋 Descripción del Proyecto

Este proyecto proporciona herramientas completas para analizar el desempeño de plantas solares fotovoltaicas mediante:

- **Dashboard interactivo** construido con Streamlit para visualización en tiempo real
- **Análisis estadístico** avanzado de datos de generación y meteorológicos
- **Procesamiento robusto** de datos con manejo de formatos temporales diversos
- **Métricas de rendimiento** clave como eficiencia de conversión y patrones horarios

## 🗂️ Estructura del Proyecto

```
solar-energy-analysis/
├── dashboards/
│   └── streamlit_app.py          # Dashboard principal con visualizaciones interactivas
├── data/
│   ├── Plant_1_Generation_Data.csv      # Datos de generación de energía
│   └── Plant_1_Weather_Sensor_Data.csv  # Datos meteorológicos
├── src/
│   ├── analysis.py               # Funciones de análisis estadístico y gráficos
│   └── data_loader.py           # Utilidades para carga y procesamiento de datos
├── requirements.txt             # Dependencias del proyecto
└── README.md
```

## 📊 Estructura de Datos

### Datos de Generación (Plant_1_Generation_Data.csv)
| Columna | Descripción | Formato |
|---------|-------------|---------|
| DATE_TIME | Timestamp de medición | "15-05-2020 00:00" (día-mes-año) |
| SOURCE_KEY | Identificador de inversor | String |
| DC_POWER | Potencia DC | kW |
| AC_POWER | Potencia AC | kW |
| DAILY_YIELD | Producción diaria acumulada | kWh |
| TOTAL_YIELD | Producción total acumulada | kWh |

### Datos Meteorológicos (Plant_1_Weather_Sensor_Data.csv)
| Columna | Descripción | Formato |
|---------|-------------|---------|
| DATE_TIME | Timestamp de medición | "2020-05-15 00:15:00" (ISO) |
| AMBIENT_TEMPERATURE | Temperatura ambiente | °C |
| MODULE_TEMPERATURE | Temperatura del módulo | °C |
| IRRADIATION | Irradiación solar | kW/m² |

## 🚀 Instalación y Uso

### Prerrequisitos
- Python 3.8+
- pip (gestor de paquetes de Python)

### Instalación

1. Clona el repositorio:
```bash
git clone <url-del-repositorio>
cd solar-energy-analysis
```

2. Instala las dependencias:
```bash
pip install -r requirements.txt
```

3. Coloca los archivos de datos en la carpeta `data/`:
   - `Plant_1_Generation_Data.csv`
   - `Plant_1_Weather_Sensor_Data.csv`

### Ejecución del Dashboard

Para lanzar el dashboard interactivo:
```bash
streamlit run dashboards/streamlit_app.py
```

El dashboard estará disponible en `http://localhost:8501`

### Ejecución de Análisis

Para ejecutar el análisis estadístico y generar gráficos:
```bash
python src/analysis.py
```

Los resultados se guardarán en la carpeta `outputs/`.

## ⚙️ Funcionalidades

### Dashboard Interactivo
- Visualización temporal de generación DC/AC y parámetros meteorológicos
- Filtros por fecha e inversor específico
- Métricas clave de rendimiento en tiempo real
- Análisis de eficiencia de conversión
- Comparativa entre inversores
- Detección de valores atípicos

### Análisis Estadístico
- Estadísticas descriptivas completas
- Análisis de correlación entre variables
- Patrones horarios de generación
- Comparativa de rendimiento por inversor
- Heatmaps de correlación
- Detección y análisis de outliers

## 📈 Métricas Clave Calculadas

- **Generación total DC/AC**: Energía total producida en kW
- **Eficiencia de conversión**: Relación entre potencia AC y DC (%)
- **Horas pico de generación**: Identificación de periodos de máxima producción
- **Correlación irradiancia-generación**: Relación entre radiación solar y producción
- **Efecto temperatura-eficiencia**: Impacto de la temperatura en el rendimiento

## 🛠️ Dependencias Principales

- **Streamlit**: Framework para aplicaciones web interactivas
- **Pandas**: Procesamiento y análisis de datos
- **Plotly**: Visualizaciones interactivas
- **Matplotlib/Seaborn**: Gráficos estáticos y avanzados
- **NumPy**: Cálculos numéricos
- **Scipy**: Análisis estadístico avanzado

## 📝 Licencia

Este proyecto está bajo la Licencia MIT. Ver el archivo LICENSE para más detalles.

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Por favor:
1. Haz fork del proyecto
2. Crea una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## 📞 Contacto

Para preguntas o sugerencias sobre este proyecto, por favor abre un issue en el repositorio o contacta al equipo de desarrollo.

---

**Nota**: Este proyecto está diseñado para datos con la estructura específica descrita. Para usar con otros datasets, pueden requerirse ajustes en el preprocesamiento de datos.