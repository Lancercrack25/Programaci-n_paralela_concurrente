"""Versión secuencial (línea base para calcular el speedup)."""

import os
import shutil

import numpy as np

from .procesamiento import BINS, procesar_imagen


def preparar_salida(dir_salida):
    """Deja `dir_salida` vacía y lista para escribir resultados."""
    if os.path.exists(dir_salida):
        shutil.rmtree(dir_salida)
    os.makedirs(dir_salida)


def ejecutar_secuencial(rutas, dir_salida, progreso=None):
    """Procesa las imágenes una tras otra y devuelve el histograma global.

    `progreso(hechas, total)` es opcional (lo usa la GUI para la barra).
    """
    preparar_salida(dir_salida)
    hist_total = np.zeros(BINS, dtype=np.int64)
    for i, ruta in enumerate(rutas, 1):
        hist_total += procesar_imagen(ruta, dir_salida)
        if progreso:
            progreso(i, len(rutas))
    return hist_total
