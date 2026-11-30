"""Pipeline paralelo de procesamiento de imágenes.

Proyecto final de Programación Paralela y Concurrente.
Compara una versión secuencial contra una versión paralela basada en
productor-consumidor (hilo productor + procesos worker + colas + Lock).
"""

from .dataset import generar_dataset, listar_imagenes
from .paralelo import ejecutar_paralelo
from .procesamiento import procesar_imagen
from .secuencial import ejecutar_secuencial

__all__ = [
    "generar_dataset",
    "listar_imagenes",
    "procesar_imagen",
    "ejecutar_secuencial",
    "ejecutar_paralelo",
]
