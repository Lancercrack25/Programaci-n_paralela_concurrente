"""Generación y lectura del dataset de imágenes de entrada."""

import os
import shutil

import numpy as np
from PIL import Image, ImageDraw

EXTENSIONES = (".png", ".jpg", ".jpeg", ".bmp")


def generar_dataset(n, tam, carpeta, semilla=42, progreso=None):
    """Genera `n` imágenes sintéticas RGB de `tam` x `tam` píxeles.

    Cada imagen es un degradado con figuras aleatorias y ruido gaussiano.
    La semilla fija hace que el dataset sea reproducible.
    `progreso(i, n)` es opcional y se llama tras cada imagen (lo usa la GUI).
    """
    if os.path.exists(carpeta):
        shutil.rmtree(carpeta)
    os.makedirs(carpeta)

    rng = np.random.default_rng(semilla)
    for i in range(n):
        # Fondo: degradado horizontal o vertical
        base = np.linspace(0, 255, tam, dtype=np.float32)
        if rng.random() < 0.5:
            fondo = np.tile(base, (tam, 1))
        else:
            fondo = np.tile(base[:, None], (1, tam))
        img = Image.fromarray(np.stack([fondo] * 3, axis=-1).astype(np.uint8))

        # Figuras aleatorias (círculos y rectángulos)
        dibujo = ImageDraw.Draw(img)
        for _ in range(20):
            x, y = (int(v) for v in rng.integers(0, tam, 2))
            lado = int(rng.integers(max(2, tam // 50), max(3, tam // 6)))
            color = tuple(int(c) for c in rng.integers(0, 255, 3))
            caja = [x, y, x + lado, y + lado]
            if rng.random() < 0.5:
                dibujo.ellipse(caja, fill=color)
            else:
                dibujo.rectangle(caja, fill=color)

        # Ruido gaussiano
        arr = np.asarray(img, dtype=np.float32) + rng.normal(0, 10, (tam, tam, 3))
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        Image.fromarray(arr).save(os.path.join(carpeta, f"img_{i:04d}.png"))
        if progreso:
            progreso(i + 1, n)


def listar_imagenes(carpeta):
    """Devuelve la lista ordenada de rutas de imágenes dentro de `carpeta`."""
    if not os.path.isdir(carpeta):
        raise FileNotFoundError(f"No existe la carpeta de datos: {carpeta}")
    rutas = sorted(
        os.path.join(carpeta, f)
        for f in os.listdir(carpeta)
        if f.lower().endswith(EXTENSIONES)
    )
    if not rutas:
        raise FileNotFoundError(f"No hay imágenes en: {carpeta}")
    return rutas
