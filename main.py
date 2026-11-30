"""Interfaz de línea de comandos del proyecto.

Ejemplos:
    python main.py generar --n 400
    python main.py secuencial
    python main.py paralelo --workers 4
    python main.py benchmark --workers 1 2 4 8 --repeticiones 3
    python main.py race
"""

import argparse
import os
import time

from pipeline_imagenes import (
    ejecutar_paralelo,
    ejecutar_secuencial,
    generar_dataset,
    listar_imagenes,
)
from pipeline_imagenes.benchmark import correr_benchmark, guardar_resultados
from pipeline_imagenes.race_demo import demo_race

DIR_DATOS = "data/entrada"
DIR_SEQ = "data/salida_secuencial"
DIR_PAR = "data/salida_paralelo"
DIR_RESULTADOS = "resultados"


def construir_parser():
    parser = argparse.ArgumentParser(description="Pipeline paralelo de imágenes")
    sub = parser.add_subparsers(dest="comando", required=True)

    p = sub.add_parser("generar", help="genera el dataset sintético")
    p.add_argument("--n", type=int, default=400, help="número de imágenes")
    p.add_argument("--tam", type=int, default=512, help="lado de cada imagen")

    sub.add_parser("secuencial", help="ejecuta la versión secuencial")

    p = sub.add_parser("paralelo", help="ejecuta la versión paralela")
    p.add_argument("--workers", type=int, default=4)

    p = sub.add_parser("benchmark", help="compara secuencial vs paralelo")
    p.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--repeticiones", type=int, default=3)

    sub.add_parser("race", help="demo de race condition con y sin lock")
    return parser


def main():
    args = construir_parser().parse_args()

    if args.comando == "generar":
        t0 = time.perf_counter()
        generar_dataset(args.n, args.tam, DIR_DATOS)
        print(f"{args.n} imágenes en {DIR_DATOS} ({time.perf_counter() - t0:.1f} s)")

    elif args.comando == "secuencial":
        rutas = listar_imagenes(DIR_DATOS)
        t0 = time.perf_counter()
        hist = ejecutar_secuencial(rutas, DIR_SEQ)
        print(f"Secuencial: {time.perf_counter() - t0:.2f} s | píxeles: {hist.sum():,}")

    elif args.comando == "paralelo":
        rutas = listar_imagenes(DIR_DATOS)
        t0 = time.perf_counter()
        hist, n = ejecutar_paralelo(rutas, args.workers, DIR_PAR)
        print(f"Paralelo ({args.workers} workers): {time.perf_counter() - t0:.2f} s "
              f"| imágenes: {n} | píxeles: {hist.sum():,}")

    elif args.comando == "benchmark":
        rutas = listar_imagenes(DIR_DATOS)
        tabla = correr_benchmark(rutas, DIR_SEQ, DIR_PAR,
                                 tuple(args.workers), args.repeticiones)
        guardar_resultados(tabla, DIR_RESULTADOS)
        print("\n" + tabla.to_string(index=False))
        print(f"\nGuardado en {os.path.abspath(DIR_RESULTADOS)}/")

    elif args.comando == "race":
        esperado = 4 * 50_000
        print(f"Esperado: {esperado:,}")
        print(f"Sin lock: {demo_race(False):,}")
        print(f"Con lock: {demo_race(True):,}")


if __name__ == "__main__":  # necesario para el modo 'spawn' (Windows/macOS)
    main()
