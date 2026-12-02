"""Versión paralela: pipeline productor-consumidor.

Arquitectura::

    [Hilo productor] --(cola_tareas acotada)--> [Worker 1..N] --(cola_resultados)--> [Agregador]
                                                      |
                                          contador compartido (Lock)

Mecanismos de concurrencia usados:
  * Multihilo: el productor corre en un hilo del proceso principal.
  * Multiprocesamiento: los workers son procesos independientes.
  * Colas: comunicación entre procesos (cola_tareas y cola_resultados).
  * Cola acotada (maxsize): control de flujo; `put()` bloquea si está llena.
  * Lock (mutex): protege el contador compartido de imágenes procesadas.
  * Poison pills (None): terminación ordenada, evita deadlock.
"""

import multiprocessing as mp
import threading

import numpy as np

from .procesamiento import BINS, procesar_imagen
from .secuencial import preparar_salida

FACTOR_COLA = 4  # capacidad de la cola de tareas = n_workers * FACTOR_COLA


def _contexto():
    """Usa 'fork' si existe (Linux/Colab) y 'spawn' en Windows/macOS."""
    metodo = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    return mp.get_context(metodo)


def worker(cola_tareas, cola_resultados, contador, dir_salida):
    """Proceso consumidor: toma rutas, procesa y reporta histogramas."""
    while True:
        ruta = cola_tareas.get()  # se bloquea hasta que haya una tarea
        if ruta is None:  # poison pill: ya no hay más trabajo
            break
        hist = procesar_imagen(ruta, dir_salida)
        with contador.get_lock():  # sección crítica
            contador.value += 1
        cola_resultados.put(hist)
    cola_resultados.put(None)  # avisa al agregador que este worker terminó


def _productor(rutas, cola_tareas, n_workers):
    """Hilo productor: encola las rutas y luego una poison pill por worker."""
    for ruta in rutas:
        cola_tareas.put(ruta)  # bloquea si la cola está llena
    for _ in range(n_workers):
        cola_tareas.put(None)


def ejecutar_paralelo(rutas, n_workers, dir_salida, progreso=None):
    """Procesa las imágenes con `n_workers` procesos.

    Devuelve (histograma_global, imagenes_procesadas_segun_contador).
    `progreso(recibidas, total)` es opcional; lo llama el agregador.
    """
    if n_workers < 1:
        raise ValueError("n_workers debe ser >= 1")
    preparar_salida(dir_salida)

    ctx = _contexto()
    cola_tareas = ctx.Queue(maxsize=n_workers * FACTOR_COLA)
    cola_resultados = ctx.Queue()
    contador = ctx.Value("i", 0)

    procesos = [
        ctx.Process(
            target=worker,
            args=(cola_tareas, cola_resultados, contador, dir_salida),
        )
        for _ in range(n_workers)
    ]
    for p in procesos:
        p.start()

    hilo = threading.Thread(target=_productor, args=(rutas, cola_tareas, n_workers))
    hilo.start()

    # Agregador: único escritor de hist_total, por eso no necesita lock
    hist_total = np.zeros(BINS, dtype=np.int64)
    terminados = 0
    recibidas = 0
    while terminados < n_workers:
        item = cola_resultados.get()
        if item is None:
            terminados += 1
        else:
            hist_total += item
            recibidas += 1
            if progreso:
                progreso(recibidas, len(rutas))

    hilo.join()
    for p in procesos:
        p.join()
    return hist_total, contador.value
