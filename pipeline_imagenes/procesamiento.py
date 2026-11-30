"""Procesamiento de una imagen (la unidad de trabajo que se paraleliza).

Es trabajo CPU-bound: por eso la versión paralela usa procesos y no hilos
(en CPython el GIL impide que los hilos ejecuten cálculo en paralelo).
"""

import os

import numpy as np
from PIL import Image
from scipy import ndimage

BINS = 256


def calcular_bordes(gris):
    """Aplica desenfoque gaussiano, mediana y Sobel a una imagen en grises.

    Recibe un arreglo 2D float32 y devuelve un arreglo 2D uint8 (0-255).
    """
    borroso = ndimage.gaussian_filter(gris, sigma=2)
    suave = ndimage.median_filter(borroso, size=5)
    sx = ndimage.sobel(suave, axis=0)
    sy = ndimage.sobel(suave, axis=1)
    magnitud = np.hypot(sx, sy)
    return (255 * magnitud / (magnitud.max() + 1e-9)).astype(np.uint8)


def procesar_imagen(ruta, dir_salida):
    """Procesa una imagen, guarda el resultado y devuelve su histograma.

    Pasos: leer -> escala de grises -> bordes -> guardar -> histograma.
    """
    gris = np.asarray(Image.open(ruta).convert("L"), dtype=np.float32)
    bordes = calcular_bordes(gris)
    Image.fromarray(bordes).save(os.path.join(dir_salida, os.path.basename(ruta)))
    return np.bincount(bordes.ravel(), minlength=BINS)
