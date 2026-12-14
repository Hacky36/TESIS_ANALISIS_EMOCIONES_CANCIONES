# Clasificación multitarea de emociones en letras musicales en español (mRoBERTa)

Código, cuadernos y resultados de la tesis **"Clasificación Multitarea de Emociones en Letras Musicales en Español mediante Fine-Tuning de mRoBERTa"**. La tesis se presentó en la Escuela Profesional de Ciencia de la Computación de la Universidad Nacional de San Agustín de Arequipa en 2026.

**Estado:** implementación completa (100 %). Están ejecutados todos los experimentos que se reportan en los Capítulos 4 y 5 de la tesis.

---

## ¿Qué hace este proyecto?

Predice la **valencia** (qué tan positiva o negativa es la emoción) y la **activación** (qué tan calmada o enérgica es) de una letra de canción en español. Con el signo de ambas ubica la letra en uno de los cuatro cuadrantes del modelo de Russell:

| Cuadrante | Valencia | Activación | Emoción típica |
|---|---|---|---|
| Q1 | + | + | alegre, eufórica |
| Q2 | − | + | tensa, enojada |
| Q3 | − | − | triste |
| Q4 | + | − | tranquila |

La pregunta de investigación es si añadir una **tarea auxiliar** ayuda a interpretar las letras. Esa tarea consiste en reconocer emociones en comentarios en español, con el subconjunto en español de BRIGHTER. Para responderla se compara el entrenamiento **multitarea (MT)** con el de **tarea única (TU)**.

## Pipeline

![Pipeline de la propuesta](img/pipeline.png)

1. **Datos:** las 2568 letras de MERGE Lyrics Complete se traducen al español verso por verso con NLLB-200. Además se usan 3875 comentarios en español de BRIGHTER, anotados con 6 emociones.
2. **Modelo:** un codificador `BSC-LT/mRoBERTa` compartido, de hasta 512 tokens, con dos cabezales: regresión de V y A para las letras, y clasificación multietiqueta para BRIGHTER.
3. **Agrupamiento de la secuencia:** A = token de inicio; B = promedio; C = atención aprendida.
4. **Entrenamiento:** muestreo alternante, con un 70 % de lotes de MERGE y un 30 % de BRIGHTER (p = 0.7). Se corre con 5 semillas (42 a 46).
5. **Evaluación:** partición de prueba de MERGE (384 letras) y validación externa con **ES-60**, que son 60 canciones escritas originalmente en español. Se usa una prueba de remuestreo pareado (bootstrap) con la regla de que el efecto sea significativo en al menos 3 de las 5 semillas.

### Arquitectura del modelo

![Arquitectura multitarea](img/arquitectura.png)

Cada lote viene de un solo corpus y activa solo su cabezal. El codificador compartido aprende de ambas tareas, y por ahí ocurre la transferencia. En tarea única no existe la rama de la derecha.

## Estructura del repositorio

```
codigo/
  datos.py            carga de MERGE y BRIGHTER, traducción, particiones y tokenización
  modelo.py           mRoBERTa compartido, agrupamientos A/B/C y cabezales
  entrenamiento.py    muestreo alternante, entrenamiento y selección por validación
  metricas.py         MSE, Pearson, R², cuadrante derivado, F1 y bootstrap pareado
notebooks/
  01_corpus_merge_traduccion.ipynb   traducción de MERGE y revisión automática
  02_corpus_brighter.ipynb           preparación de BRIGHTER (español)
  03_linea_base_tarea_unica.ipynb    TU-A, TU-B y TU-C (5 semillas)
  04_multitarea.ipynb                MT-A, MT-B y MT-C, y sensibilidad a p (0.5 / 0.7 / 0.9)
  06_analisis_resultados.ipynb       tablas, bootstrap y gráficas
  07_analisis_cualitativo.ipynb      confusión, casos cerca de los ejes, atención y ablación de versos
  08_evaluacion_ES60                 evaluación de todas las configuraciones sobre ES-60
img/                                 figuras de este README
resultados/
  <CONFIG>_s<SEMILLA>/               una carpeta por corrida (40 corridas)
    historial.json                   pérdidas y error de validación por época
    resultados_test.json             métricas en la prueba de MERGE
    predicciones_test.csv            V/A reales y predichas (MERGE)
    predicciones_ES60.csv            V/A de referencia y predichas (ES-60)
    probabilidades_brighter_test.csv probabilidades de las 6 emociones (solo MT)
  tabla_*.csv                        tablas que se reportan en la tesis
  ES60/tabla_ES60_*.csv              tablas de la validación ES-60
  *.png                              figuras de la tesis
```

Las configuraciones son `TU-A`, `TU-B`, `TU-C`, `MT-A`, `MT-B`, `MT-C`, `MT-B-p05` y `MT-B-p09`, cada una con las semillas 42 a 46.

## Resultados principales

**Prueba de MERGE traducido** (media ± desviación estándar, 5 semillas):

| Config. | F1 cuadrante | R² valencia | R² activación |
|---|---|---|---|
| TU-A | .686 ± .022 | .553 ± .006 | .358 ± .017 |
| **TU-B** | **.707 ± .009** | .539 ± .014 | **.401 ± .009** |
| TU-C | .702 ± .012 | .543 ± .015 | .397 ± .012 |
| MT-A | .711 ± .008 | .536 ± .025 | .345 ± .023 |
| MT-B | .705 ± .010 | .536 ± .010 | .385 ± .028 |
| MT-C | .711 ± .034 | .534 ± .014 | .371 ± .032 |
| Línea base MERGE (inglés, regresión) | .674 | .569 | .366 |

![F1 y R² por configuración y semilla](img/resultados_5_semillas.png)
*Media de 5 semillas (barra) y cada semilla (punto). Azul: tarea única; naranja: multitarea.*

- **Multitarea frente a tarea única:** ninguna comparación cumple el criterio de evidencia (significativa en ≥3/5 semillas). MT-A mejora el F1 en las 5 semillas (+2.5 puntos), pero solo es significativa en 1. Con MT, la activación tiende a empeorar.
- **Agrupamiento:** solo influye en la activación. El token de inicio (A) es peor, y B y C son equivalentes.
![Sensibilidad a p](img/sensibilidad_p.png)
*Sensibilidad de MT-B a la proporción de lotes de MERGE (p = 1 equivale a tarea única).*

- **ES-60:** todas las configuraciones superan al azar (F1 de 0.38 a 0.43, frente a 0.245 del azar), pero quedan unos 30 puntos por debajo de MERGE. La tarea auxiliar tampoco mejora el resultado en este corpus.
- **Configuración recomendada:** TU-B, que tiene el menor error de validación y la mejor activación.

### Ejemplo de una corrida (MT-B, semilla 42)

![Curvas y dispersión](img/dispersion_mtb_s42.png)
*Izquierda: pérdidas por época. Centro y derecha: valores predichos frente a los reales; la diagonal es la predicción perfecta.*

![Matriz de confusión](img/confusion_mtb_s42.png)

El error más común es **Q1 → Q4**: el modelo reconoce la valencia positiva, pero subestima la activación.

### Validación externa ES-60

![ES-60 frente al azar](img/es60_f1_vs_azar.png)

![MERGE frente a ES-60](img/merge_vs_es60.png)

![ES-60: tarea única frente a multitarea](img/es60_tu_vs_mt.png)

### Pesos de atención (agrupamiento C)

![Atención por verso](img/atencion_L017-133.png)
*La atención aprendida es casi uniforme: el peso de cada verso depende de su longitud.*

El detalle completo está en el Capítulo 5 de la tesis.

## Cómo reproducir

**Entorno usado:** Windows, Anaconda (Python 3.8), PyTorch 2.4.1 + CUDA 12.1, GPU NVIDIA RTX 3050 de 6 GB.

```bash
conda create -n TESIS python=3.8
conda activate TESIS
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets sentencepiece scikit-learn scipy pandas matplotlib openpyxl jupyter
```

Ejecuta los cuadernos en orden: 01 → 02 → 03 → 04 → 06 → 07 → 08. Cada entrenamiento guarda su carpeta en `resultados/`. Si una corrida ya existe, se salta.

Para ahorrar memoria en la GPU de 6 GB se usan micro-lotes con acumulación de gradiente, precisión mixta y la tabla de embeddings de palabras congelada.

## Datos

Los corpus **no están en el repositorio** por las licencias de sus autores:

- **MERGE Lyrics Complete:** Louro et al. (Zenodo).
- **BRIGHTER:** Muhammad et al., 2025 (Hugging Face, subconjunto `esp`).
- **ES-60:** las letras tienen derechos de autor. Las canciones (título, artista, género, década y país) están en el Anexo B de la tesis, y cada letra se puede recuperar desde LRCLIB.

## Autor

Jheeremy Manuel Alvarez Astete, Escuela Profesional de Ciencia de la Computación, UNSA, 2026.
