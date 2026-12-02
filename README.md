# Pipeline paralelo de procesamiento de imágenes

Proyecto final de **Programación Paralela y Concurrente** (CUCEI, Universidad de Guadalajara).
Profesor: Zeus Gutierrez Cobian · Integrantes: _(completar)_

Sistema que aplica un pipeline de visión (escala de grises → desenfoque gaussiano → filtro de
mediana → detección de bordes Sobel → histograma) a un conjunto de imágenes, y compara una
**versión secuencial** contra una **versión paralela** con métricas de speedup y eficiencia.

## Técnicas de concurrencia aplicadas

| Técnica | Dónde |
|---|---|
| Multiprocesamiento | Workers como procesos (evita el GIL en trabajo de CPU) |
| Multihilo | El productor corre en un hilo del proceso principal |
| Productor–consumidor con colas | `cola_tareas` y `cola_resultados` (`multiprocessing.Queue`) |
| Control de flujo (semáforo implícito) | `cola_tareas` acotada: `put()` bloquea si está llena |
| Mutex / Lock | Contador compartido de imágenes procesadas (`Value.get_lock()`) |
| Terminación ordenada | _Poison pills_ (`None`) para evitar deadlock |

## Arquitectura

```
 [Hilo productor] --(cola_tareas acotada)--> [Worker 1..N] --(cola_resultados)--> [Agregador]
                                                   |
                                       contador compartido (Lock)
```

- **Race condition:** el contador compartido se protege con Lock (ver `python main.py race`).
- **Deadlock:** cada worker recibe una poison pill y avisa al agregador antes de terminar.
- **Saturación de memoria:** la cola de tareas es acotada.
- El agregador es el único que escribe el histograma global, por lo que no requiere lock.

## Estructura del repositorio

```
.
├── main.py                     # CLI: generar | secuencial | paralelo | benchmark | race
├── gui.py                      # interfaz gráfica (customtkinter)
├── pipeline_imagenes/
│   ├── dataset.py              # generación y lectura del dataset
│   ├── procesamiento.py        # procesamiento de UNA imagen (unidad de trabajo)
│   ├── config.py               # rutas compartidas por CLI y GUI
│   ├── secuencial.py           # versión secuencial (línea base)
│   ├── paralelo.py             # versión paralela (productor-consumidor)
│   ├── race_demo.py            # demo de race condition con/sin Lock
│   └── benchmark.py            # tiempos, speedup, eficiencia, gráficas
├── tests/test_pipeline.py      # pruebas mínimas de correctitud
├── notebooks/colab_demo.ipynb  # ejecución en Google Colab
└── requirements.txt
```

## Requisitos e instalación

Python 3.9 o superior.

```bash
git clone <URL-DEL-REPO>
cd pipeline-imagenes-paralelo
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Ejecución

```bash
python main.py generar --n 400 --tam 512     # 1) genera el dataset en data/entrada
python main.py secuencial                    # 2) versión secuencial
python main.py paralelo --workers 4          # 3) versión paralela
python main.py benchmark --workers 1 2 4 8 --repeticiones 3   # 4) comparación completa
python main.py race                          # 5) demo de race condition
```

El benchmark guarda `resultados/resultados.csv` y `resultados/resultados.png`.
Para usar imágenes propias, copia tus `.png/.jpg` a `data/entrada/` y omite el paso 1.

## Interfaz gráfica

```bash
python gui.py
```

Pestañas: **Ejecución** (generar dataset, secuencial, paralelo y benchmark con barra de progreso y
bitácora), **Resultados** (tarjetas de resumen, tabla y gráficas de tiempo, speedup y eficiencia),
**Galería** (imagen original, bordes procesados e histograma), **Race condition** (demo con y sin
Lock) y **Arquitectura** (diagrama del pipeline). El trabajo pesado corre en un hilo aparte para
que la ventana no se congele. La GUI usa las mismas funciones que la línea de comandos.

## Pruebas

```bash
python -m unittest discover -s tests -v
```

Verifican que el histograma paralelo sea idéntico al secuencial (con 1, 2 y 4 workers),
que el contador con Lock no pierda actualizaciones, que se generen todas las salidas y que
se rechacen configuraciones inválidas.

## Métricas

- **Speedup** = T(secuencial) / T(paralelo)
- **Eficiencia** = Speedup / número de workers

## Resultados

_(Pegar aquí la tabla de `resultados/resultados.csv` y la gráfica `resultados.png`, indicando
el equipo donde se midió: CPU, núcleos y RAM.)_

## Notas

- El speedup está limitado por el número de núcleos físicos de la máquina (Colab suele dar 2).
- En Windows/macOS se usa el modo `spawn` automáticamente; el `if __name__ == "__main__"` de
  `main.py` es necesario por eso.
