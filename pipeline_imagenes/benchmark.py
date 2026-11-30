"""Benchmark secuencial vs paralelo: tiempos, speedup, eficiencia y gráficas."""

import os
import time

import matplotlib

matplotlib.use("Agg")  # sin interfaz gráfica (sirve en servidores y Colab)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .paralelo import ejecutar_paralelo  # noqa: E402
from .secuencial import ejecutar_secuencial  # noqa: E402


def _medir(funcion, repeticiones):
    """Ejecuta `funcion` varias veces y devuelve el tiempo promedio (s)."""
    tiempos = []
    for _ in range(repeticiones):
        t0 = time.perf_counter()
        funcion()
        tiempos.append(time.perf_counter() - t0)
    return float(np.mean(tiempos))


def correr_benchmark(rutas, dir_seq, dir_par, workers=(1, 2, 4, 8), repeticiones=3):
    """Mide la versión secuencial y la paralela con cada cantidad de workers.

    Devuelve un DataFrame con: Version, Workers, Tiempo (s), Speedup, Eficiencia.
    Speedup = T_secuencial / T_paralelo; Eficiencia = Speedup / Workers.
    """
    t_seq = _medir(lambda: ejecutar_secuencial(rutas, dir_seq), repeticiones)
    filas = [{"Version": "Secuencial", "Workers": 1, "Tiempo (s)": t_seq,
              "Speedup": 1.0, "Eficiencia": 1.0}]
    print(f"Secuencial: {t_seq:.2f} s")

    for n in workers:
        t_par = _medir(lambda n=n: ejecutar_paralelo(rutas, n, dir_par), repeticiones)
        speedup = t_seq / t_par
        filas.append({"Version": "Paralelo", "Workers": n, "Tiempo (s)": t_par,
                      "Speedup": speedup, "Eficiencia": speedup / n})
        print(f"Paralelo {n} workers: {t_par:.2f} s | speedup {speedup:.2f}")

    return pd.DataFrame(filas).round(2)


def guardar_resultados(tabla, carpeta):
    """Guarda la tabla (CSV) y las gráficas de tiempo y speedup (PNG)."""
    os.makedirs(carpeta, exist_ok=True)
    tabla.to_csv(os.path.join(carpeta, "resultados.csv"), index=False)

    par = tabla[tabla["Version"] == "Paralelo"]
    t_seq = tabla.loc[tabla["Version"] == "Secuencial", "Tiempo (s)"].iloc[0]

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    etiquetas = ["Seq"] + [str(n) for n in par["Workers"]]
    ax[0].bar(etiquetas, [t_seq] + list(par["Tiempo (s)"]), color="steelblue")
    ax[0].set(title="Tiempo de ejecución", xlabel="Workers", ylabel="Segundos")

    ax[1].plot(par["Workers"], par["Speedup"], "o-", label="Speedup real")
    ax[1].plot(par["Workers"], par["Workers"], "--", color="gray", label="Ideal")
    ax[1].set(title="Speedup", xlabel="Workers", ylabel="T_seq / T_par")
    ax[1].legend()

    fig.tight_layout()
    fig.savefig(os.path.join(carpeta, "resultados.png"), dpi=150)
    plt.close(fig)
