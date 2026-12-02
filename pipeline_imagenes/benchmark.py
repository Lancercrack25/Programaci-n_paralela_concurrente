"""Benchmark secuencial vs paralelo: tiempos, speedup, eficiencia y gráficas.

No usa pyplot: las figuras se construyen con `matplotlib.figure.Figure`, así
sirven igual para guardar un PNG (CLI) o para incrustarse en la GUI (Tkinter).
"""

import os
import time

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .paralelo import ejecutar_paralelo
from .secuencial import ejecutar_secuencial


def _medir(funcion, repeticiones, al_repetir=None):
    """Ejecuta `funcion` varias veces y devuelve el tiempo promedio (s)."""
    tiempos = []
    for _ in range(repeticiones):
        t0 = time.perf_counter()
        funcion()
        tiempos.append(time.perf_counter() - t0)
        if al_repetir:
            al_repetir()
    return float(np.mean(tiempos))


def correr_benchmark(rutas, dir_seq, dir_par, workers=(1, 2, 4, 8),
                     repeticiones=3, log=print, progreso=None):
    """Mide la versión secuencial y la paralela con cada cantidad de workers.

    Devuelve un DataFrame con: Version, Workers, Tiempo (s), Speedup, Eficiencia.
    Speedup = T_secuencial / T_paralelo; Eficiencia = Speedup / Workers.
    `log(texto)` y `progreso(paso, total)` son opcionales (los usa la GUI).
    """
    total = (1 + len(workers)) * repeticiones
    hechos = {"n": 0}

    def avanzar():
        hechos["n"] += 1
        if progreso:
            progreso(hechos["n"], total)

    t_seq = _medir(lambda: ejecutar_secuencial(rutas, dir_seq), repeticiones, avanzar)
    filas = [{"Version": "Secuencial", "Workers": 1, "Tiempo (s)": t_seq,
              "Speedup": 1.0, "Eficiencia": 1.0}]
    log(f"Secuencial: {t_seq:.2f} s")

    for n in workers:
        t_par = _medir(lambda n=n: ejecutar_paralelo(rutas, n, dir_par),
                       repeticiones, avanzar)
        speedup = t_seq / t_par
        filas.append({"Version": "Paralelo", "Workers": n, "Tiempo (s)": t_par,
                      "Speedup": speedup, "Eficiencia": speedup / n})
        log(f"Paralelo {n} workers: {t_par:.2f} s | speedup {speedup:.2f}")

    return pd.DataFrame(filas).round(2)


def estilizar_ejes(ejes, fondo, texto):
    """Aplica colores a los ejes (para tema claro u oscuro)."""
    for ax in ejes:
        ax.set_facecolor(fondo)
        ax.tick_params(colors=texto)
        ax.title.set_color(texto)
        ax.xaxis.label.set_color(texto)
        ax.yaxis.label.set_color(texto)
        for borde in ax.spines.values():
            borde.set_color(texto)


def crear_figura(tabla, oscuro=False):
    """Crea la figura con tiempo, speedup (real vs ideal) y eficiencia."""
    fondo, texto = ("#242424", "#e6e6e6") if oscuro else ("white", "black")
    par = tabla[tabla["Version"] == "Paralelo"]
    t_seq = tabla.loc[tabla["Version"] == "Secuencial", "Tiempo (s)"].iloc[0]
    workers = [str(n) for n in par["Workers"]]

    fig = Figure(figsize=(15, 4), facecolor=fondo)
    ax1, ax2, ax3 = fig.subplots(1, 3)

    ax1.bar(["Seq"] + workers, [t_seq] + list(par["Tiempo (s)"]), color="#2f80c9")
    ax1.set(title="Tiempo de ejecución", xlabel="Workers", ylabel="Segundos")

    ax2.plot(par["Workers"], par["Speedup"], "o-", color="#2fb39a", label="Real")
    ax2.plot(par["Workers"], par["Workers"], "--", color="#999999", label="Ideal")
    ax2.set(title="Speedup", xlabel="Workers", ylabel="T_seq / T_par")
    leyenda = ax2.legend()
    leyenda.get_frame().set_facecolor(fondo)
    for t in leyenda.get_texts():
        t.set_color(texto)

    ax3.bar(workers, par["Eficiencia"], color="#d9822b")
    ax3.axhline(1.0, linestyle="--", color="#999999")
    ax3.set(title="Eficiencia", xlabel="Workers", ylabel="Speedup / workers",
            ylim=(0, 1.15))

    estilizar_ejes([ax1, ax2, ax3], fondo, texto)
    fig.tight_layout()
    return fig


def guardar_resultados(tabla, carpeta):
    """Guarda la tabla (CSV) y las gráficas (PNG)."""
    os.makedirs(carpeta, exist_ok=True)
    tabla.to_csv(os.path.join(carpeta, "resultados.csv"), index=False)
    crear_figura(tabla).savefig(os.path.join(carpeta, "resultados.png"), dpi=150)
