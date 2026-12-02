"""Interfaz gráfica del proyecto (customtkinter).

Uso:  python gui.py

Pestañas:
  * Ejecución: genera el dataset, corre secuencial/paralelo/benchmark con barra
    de progreso y bitácora en vivo.
  * Resultados: tarjetas de resumen, tabla (pandas) y gráficas de tiempo,
    speedup y eficiencia.
  * Galería: imagen original vs. bordes procesados, con su histograma.
  * Race condition: demo del contador compartido con y sin Lock.
  * Arquitectura: diagrama del pipeline productor-consumidor.

El trabajo pesado corre en un hilo aparte para que la ventana no se congele; el
hilo se comunica con la interfaz mediante una cola (queue.Queue).
"""

import multiprocessing as mp
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import customtkinter as ctk
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image

from pipeline_imagenes import (
    ejecutar_paralelo,
    ejecutar_secuencial,
    generar_dataset,
    listar_imagenes,
)
from pipeline_imagenes.benchmark import (
    correr_benchmark,
    crear_figura,
    estilizar_ejes,
    guardar_resultados,
)
from pipeline_imagenes.config import DIR_DATOS, DIR_PAR, DIR_RESULTADOS, DIR_SEQ
from pipeline_imagenes.race_demo import demo_race

FONDO = "#242424"
TEXTO = "#e6e6e6"
AZUL = "#2f80c9"
VERDE = "#2fb39a"
NARANJA = "#d9822b"


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.title("Pipeline paralelo de imágenes – Programación Paralela y Concurrente")
        self.geometry("1280x820")
        self.minsize(1100, 720)

        self.cola = queue.Queue()  # mensajes del hilo de trabajo hacia la interfaz
        self.ocupado = False
        self.botones = []
        self.tabla = None
        self.rutas_galeria = []
        self.indice = 0
        self.canvas_graficas = None
        self.canvas_hist = None

        self.tabs = ctk.CTkTabview(self)
        self.tabs.pack(fill="both", expand=True, padx=16, pady=16)
        for nombre in ("Ejecución", "Resultados", "Galería", "Race condition", "Arquitectura"):
            self.tabs.add(nombre)

        self._crear_ejecucion(self.tabs.tab("Ejecución"))
        self._crear_resultados(self.tabs.tab("Resultados"))
        self._crear_galeria(self.tabs.tab("Galería"))
        self._crear_race(self.tabs.tab("Race condition"))
        self._crear_arquitectura(self.tabs.tab("Arquitectura"))

        self.after(100, self._procesar_cola)
        self._cargar_resultados_guardados()
        self._refrescar_galeria()

    # ------------------------------------------------------------------ #
    # Infraestructura: ejecutar tareas en un hilo y recibir mensajes
    # ------------------------------------------------------------------ #
    def _lanzar(self, funcion, al_terminar=None):
        """Ejecuta `funcion` en un hilo; `al_terminar` corre en el hilo de la GUI."""
        if self.ocupado:
            return
        self.ocupado = True
        for b in self.botones:
            b.configure(state="disabled")
        self.barra.set(0)

        def tarea():
            try:
                funcion()
                self.cola.put(("fin", al_terminar))
            except Exception as e:  # se muestra en la bitácora
                self.cola.put(("error", f"{type(e).__name__}: {e}"))

        threading.Thread(target=tarea, daemon=True).start()

    def _procesar_cola(self):
        """Lee los mensajes del hilo de trabajo (se llama cada 100 ms)."""
        try:
            while True:
                msg = self.cola.get_nowait()
                if msg[0] == "log":
                    self._log(msg[1])
                elif msg[0] == "progreso":
                    self.barra.set(msg[1] / max(msg[2], 1))
                    self.estado.configure(text=f"Progreso: {msg[1]} / {msg[2]}")
                elif msg[0] == "error":
                    self._log("ERROR: " + msg[1])
                    self._terminar()
                elif msg[0] == "fin":
                    self._terminar()
                    if msg[1]:
                        msg[1]()
        except queue.Empty:
            pass
        self.after(100, self._procesar_cola)

    def _terminar(self):
        self.ocupado = False
        for b in self.botones:
            b.configure(state="normal")
        self.estado.configure(text="Listo")

    def _log(self, texto):
        self.bitacora.configure(state="normal")
        self.bitacora.insert("end", texto + "\n")
        self.bitacora.see("end")
        self.bitacora.configure(state="disabled")

    def _log_hilo(self, texto):
        self.cola.put(("log", texto))

    def _progreso_hilo(self, hechos, total):
        self.cola.put(("progreso", hechos, total))

    def _leer_entero(self, entrada, nombre, minimo=1):
        try:
            valor = int(entrada.get())
            if valor < minimo:
                raise ValueError
            return valor
        except ValueError:
            self._log(f"'{nombre}' debe ser un entero >= {minimo}")
            return None

    # ------------------------------------------------------------------ #
    # Pestaña Ejecución
    # ------------------------------------------------------------------ #
    def _crear_ejecucion(self, tab):
        izq = ctk.CTkFrame(tab, width=340)
        izq.pack(side="left", fill="y", padx=(0, 12), pady=4)
        izq.pack_propagate(False)

        ctk.CTkLabel(izq, text="Configuración", font=ctk.CTkFont(size=20, weight="bold")
                     ).pack(anchor="w", padx=20, pady=(20, 10))

        def campo(texto, valor):
            ctk.CTkLabel(izq, text=texto).pack(anchor="w", padx=20)
            e = ctk.CTkEntry(izq)
            e.insert(0, valor)
            e.pack(fill="x", padx=20, pady=(0, 10))
            return e

        self.e_n = campo("Número de imágenes", "400")
        self.e_tam = campo("Tamaño (píxeles por lado)", "512")
        self.e_workers = campo("Workers (ejecución paralela)", "4")
        self.e_lista = campo("Workers del benchmark (separados por espacio)", "1 2 4 8")
        self.e_reps = campo("Repeticiones por configuración", "3")
        ctk.CTkLabel(izq, text=f"Núcleos lógicos detectados: {os.cpu_count()}",
                     text_color="gray70").pack(anchor="w", padx=20, pady=(0, 10))

        def boton(texto, comando, color=None):
            b = ctk.CTkButton(izq, text=texto, command=comando,
                              **({"fg_color": color} if color else {}))
            b.pack(fill="x", padx=20, pady=4)
            self.botones.append(b)

        boton("1. Generar dataset", self._accion_generar)
        boton("2. Ejecutar secuencial", self._accion_secuencial)
        boton("3. Ejecutar paralelo", self._accion_paralelo)
        boton("4. Benchmark completo", self._accion_benchmark, VERDE)

        der = ctk.CTkFrame(tab)
        der.pack(side="left", fill="both", expand=True, pady=4)
        ctk.CTkLabel(der, text="Bitácora", font=ctk.CTkFont(size=20, weight="bold")
                     ).pack(anchor="w", padx=20, pady=(20, 6))
        self.bitacora = ctk.CTkTextbox(der, font=ctk.CTkFont(family="Consolas", size=14))
        self.bitacora.pack(fill="both", expand=True, padx=20)
        self.bitacora.configure(state="disabled")
        self.barra = ctk.CTkProgressBar(der)
        self.barra.pack(fill="x", padx=20, pady=(14, 4))
        self.barra.set(0)
        self.estado = ctk.CTkLabel(der, text="Listo", anchor="w")
        self.estado.pack(fill="x", padx=20, pady=(0, 16))
        self._log("Orden sugerido: generar dataset → benchmark completo.")

    def _accion_generar(self):
        n = self._leer_entero(self.e_n, "Número de imágenes")
        tam = self._leer_entero(self.e_tam, "Tamaño", 16)
        if n is None or tam is None:
            return

        def trabajo():
            self._log_hilo(f"Generando {n} imágenes de {tam}x{tam}...")
            t0 = time.perf_counter()
            generar_dataset(n, tam, DIR_DATOS, progreso=self._progreso_hilo)
            self._log_hilo(f"Listo en {time.perf_counter() - t0:.1f} s")

        self._lanzar(trabajo, self._refrescar_galeria)

    def _rutas_o_aviso(self):
        try:
            return listar_imagenes(DIR_DATOS)
        except FileNotFoundError:
            self._log("No hay dataset. Presiona '1. Generar dataset' primero.")
            return None

    def _accion_secuencial(self):
        rutas = self._rutas_o_aviso()
        if rutas is None:
            return

        def trabajo():
            self._log_hilo(f"Secuencial sobre {len(rutas)} imágenes...")
            t0 = time.perf_counter()
            hist = ejecutar_secuencial(rutas, DIR_SEQ, progreso=self._progreso_hilo)
            self._log_hilo(f"Secuencial: {time.perf_counter() - t0:.2f} s "
                           f"| píxeles contados: {hist.sum():,}")

        self._lanzar(trabajo, self._refrescar_galeria)

    def _accion_paralelo(self):
        rutas = self._rutas_o_aviso()
        n = self._leer_entero(self.e_workers, "Workers")
        if rutas is None or n is None:
            return

        def trabajo():
            self._log_hilo(f"Paralelo con {n} workers sobre {len(rutas)} imágenes...")
            t0 = time.perf_counter()
            hist, hechas = ejecutar_paralelo(rutas, n, DIR_PAR, progreso=self._progreso_hilo)
            self._log_hilo(f"Paralelo ({n} workers): {time.perf_counter() - t0:.2f} s "
                           f"| contador con Lock: {hechas} | píxeles: {hist.sum():,}")

        self._lanzar(trabajo, self._refrescar_galeria)

    def _accion_benchmark(self):
        rutas = self._rutas_o_aviso()
        reps = self._leer_entero(self.e_reps, "Repeticiones")
        try:
            lista = tuple(int(x) for x in self.e_lista.get().split())
            if not lista or min(lista) < 1:
                raise ValueError
        except ValueError:
            self._log("'Workers del benchmark' debe ser una lista de enteros, ej: 1 2 4 8")
            return
        if rutas is None or reps is None:
            return

        def trabajo():
            self._log_hilo(f"Benchmark: workers {lista}, {reps} repeticiones "
                           "(puede tardar varios minutos)...")
            tabla = correr_benchmark(rutas, DIR_SEQ, DIR_PAR, lista, reps,
                                     log=self._log_hilo, progreso=self._progreso_hilo)
            guardar_resultados(tabla, DIR_RESULTADOS)
            self.tabla = tabla
            self._log_hilo(f"Resultados guardados en {os.path.abspath(DIR_RESULTADOS)}")

        def al_terminar():
            self._mostrar_resultados()
            self._refrescar_galeria()
            self.tabs.set("Resultados")

        self._lanzar(trabajo, al_terminar)

    # ------------------------------------------------------------------ #
    # Pestaña Resultados
    # ------------------------------------------------------------------ #
    def _crear_resultados(self, tab):
        tarjetas = ctk.CTkFrame(tab, fg_color="transparent")
        tarjetas.pack(fill="x", pady=(4, 10))
        self.lbl_tarjetas = {}
        for clave, titulo in (("seq", "Tiempo secuencial"), ("par", "Mejor tiempo paralelo"),
                              ("spd", "Mayor speedup"), ("efi", "Eficiencia con ese speedup")):
            t = ctk.CTkFrame(tarjetas)
            t.pack(side="left", fill="x", expand=True, padx=6)
            ctk.CTkLabel(t, text=titulo, text_color="gray70").pack(pady=(10, 0))
            v = ctk.CTkLabel(t, text="–", font=ctk.CTkFont(size=28, weight="bold"))
            v.pack(pady=(0, 10))
            self.lbl_tarjetas[clave] = v

        estilo = ttk.Style()
        estilo.theme_use("clam")
        estilo.configure("Treeview", background="#2b2b2b", fieldbackground="#2b2b2b",
                         foreground=TEXTO, rowheight=30, borderwidth=0, font=("Segoe UI", 11))
        estilo.configure("Treeview.Heading", background="#1f538d", foreground="white",
                         font=("Segoe UI", 11, "bold"))
        estilo.map("Treeview", background=[("selected", "#1f538d")])

        self.tree = ttk.Treeview(tab, show="headings", height=6)
        self.tree.pack(fill="x", padx=6)

        self.marco_graficas = ctk.CTkFrame(tab, fg_color=FONDO)
        self.marco_graficas.pack(fill="both", expand=True, padx=6, pady=10)
        self.lbl_sin_datos = ctk.CTkLabel(
            self.marco_graficas, text="Aún no hay resultados. Corre el benchmark en la pestaña Ejecución.")
        self.lbl_sin_datos.pack(expand=True)

        barra = ctk.CTkFrame(tab, fg_color="transparent")
        barra.pack(fill="x", padx=6)
        ctk.CTkButton(barra, text="Abrir carpeta de resultados",
                      command=lambda: self._abrir_carpeta(DIR_RESULTADOS)).pack(side="left")

    def _cargar_resultados_guardados(self):
        ruta = os.path.join(DIR_RESULTADOS, "resultados.csv")
        if os.path.exists(ruta):
            self.tabla = pd.read_csv(ruta)
            self._mostrar_resultados()

    def _mostrar_resultados(self):
        tabla = self.tabla
        if tabla is None:
            return
        self.tree.delete(*self.tree.get_children())
        columnas = list(tabla.columns)
        self.tree["columns"] = columnas
        for c in columnas:
            self.tree.heading(c, text=c)
            self.tree.column(c, anchor="center", width=140)
        for _, fila in tabla.iterrows():
            self.tree.insert("", "end", values=[fila[c] for c in columnas])

        par = tabla[tabla["Version"] == "Paralelo"]
        mejor = par.loc[par["Speedup"].idxmax()]
        self.lbl_tarjetas["seq"].configure(
            text=f"{tabla.loc[tabla['Version'] == 'Secuencial', 'Tiempo (s)'].iloc[0]:.2f} s")
        self.lbl_tarjetas["par"].configure(text=f"{par['Tiempo (s)'].min():.2f} s")
        self.lbl_tarjetas["spd"].configure(text=f"{mejor['Speedup']:.2f}x ({int(mejor['Workers'])} w)")
        self.lbl_tarjetas["efi"].configure(text=f"{mejor['Eficiencia'] * 100:.0f}%")

        if self.lbl_sin_datos is not None:
            self.lbl_sin_datos.destroy()
            self.lbl_sin_datos = None
        if self.canvas_graficas is not None:
            self.canvas_graficas.get_tk_widget().destroy()
        self.canvas_graficas = FigureCanvasTkAgg(crear_figura(tabla, oscuro=True),
                                                 master=self.marco_graficas)
        self.canvas_graficas.draw()
        self.canvas_graficas.get_tk_widget().pack(fill="both", expand=True)

    @staticmethod
    def _abrir_carpeta(carpeta):
        os.makedirs(carpeta, exist_ok=True)
        ruta = os.path.abspath(carpeta)
        if sys.platform.startswith("win"):
            os.startfile(ruta)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", ruta])
        else:
            subprocess.Popen(["xdg-open", ruta])

    # ------------------------------------------------------------------ #
    # Pestaña Galería
    # ------------------------------------------------------------------ #
    def _crear_galeria(self, tab):
        barra = ctk.CTkFrame(tab, fg_color="transparent")
        barra.pack(fill="x", pady=(4, 10))
        ctk.CTkButton(barra, text="◀ Anterior", width=110,
                      command=lambda: self._mover_galeria(-1)).pack(side="left", padx=4)
        ctk.CTkButton(barra, text="Siguiente ▶", width=110,
                      command=lambda: self._mover_galeria(1)).pack(side="left", padx=4)
        self.lbl_galeria = ctk.CTkLabel(barra, text="Sin imágenes")
        self.lbl_galeria.pack(side="left", padx=16)

        cuerpo = ctk.CTkFrame(tab, fg_color="transparent")
        cuerpo.pack(fill="both", expand=True)
        for col in range(3):
            cuerpo.grid_columnconfigure(col, weight=1, uniform="g")
        cuerpo.grid_rowconfigure(1, weight=1)
        for col, titulo in enumerate(("Original", "Bordes (procesada)", "Histograma de bordes")):
            ctk.CTkLabel(cuerpo, text=titulo, font=ctk.CTkFont(size=16, weight="bold")
                         ).grid(row=0, column=col, pady=(0, 6))
        self.img_original = ctk.CTkLabel(cuerpo, text="")
        self.img_original.grid(row=1, column=0, padx=8, sticky="n")
        self.img_bordes = ctk.CTkLabel(cuerpo, text="")
        self.img_bordes.grid(row=1, column=1, padx=8, sticky="n")
        self.marco_hist = ctk.CTkFrame(cuerpo, fg_color=FONDO)
        self.marco_hist.grid(row=1, column=2, padx=8, sticky="nsew")

    def _refrescar_galeria(self):
        try:
            self.rutas_galeria = listar_imagenes(DIR_DATOS)
        except FileNotFoundError:
            self.rutas_galeria = []
        self.indice = min(self.indice, max(len(self.rutas_galeria) - 1, 0))
        self._mostrar_galeria()

    def _mover_galeria(self, paso):
        if self.rutas_galeria:
            self.indice = (self.indice + paso) % len(self.rutas_galeria)
            self._mostrar_galeria()

    def _mostrar_galeria(self):
        if not self.rutas_galeria:
            self.lbl_galeria.configure(text="Sin imágenes. Genera el dataset primero.")
            return
        ruta = self.rutas_galeria[self.indice]
        nombre = os.path.basename(ruta)
        self.lbl_galeria.configure(text=f"{nombre}   ({self.indice + 1} / {len(self.rutas_galeria)})")

        original = Image.open(ruta)
        self.foto_original = ctk.CTkImage(original, size=(360, 360))
        self.img_original.configure(image=self.foto_original, text="")

        ruta_bordes = next((os.path.join(d, nombre) for d in (DIR_PAR, DIR_SEQ)
                            if os.path.exists(os.path.join(d, nombre))), None)
        if ruta_bordes is None:
            self.img_bordes.configure(image=None, text="Aún no procesada.\nEjecuta secuencial o paralelo.")
            return
        bordes = Image.open(ruta_bordes)
        self.foto_bordes = ctk.CTkImage(bordes, size=(360, 360))
        self.img_bordes.configure(image=self.foto_bordes, text="")

        hist = np.bincount(np.asarray(bordes.convert("L")).ravel(), minlength=256)
        fig = Figure(figsize=(4, 3.6), facecolor=FONDO)
        ax = fig.add_subplot(111)
        ax.bar(range(256), hist, color=AZUL, width=1.0)
        ax.set(yscale="log", xlabel="Intensidad", ylabel="Píxeles (escala log)")
        estilizar_ejes([ax], FONDO, TEXTO)
        fig.tight_layout()
        if self.canvas_hist is not None:
            self.canvas_hist.get_tk_widget().destroy()
        self.canvas_hist = FigureCanvasTkAgg(fig, master=self.marco_hist)
        self.canvas_hist.draw()
        self.canvas_hist.get_tk_widget().pack(fill="both", expand=True)

    # ------------------------------------------------------------------ #
    # Pestaña Race condition
    # ------------------------------------------------------------------ #
    def _crear_race(self, tab):
        ctk.CTkLabel(tab, font=ctk.CTkFont(size=20, weight="bold"),
                     text="Contador compartido: 4 procesos × 50,000 incrementos").pack(pady=(16, 4))
        ctk.CTkLabel(tab, text_color="gray70", justify="center",
                     text="Incrementar es leer → sumar → escribir. Sin Lock, dos procesos pueden "
                          "leer el mismo valor y se pierde una suma.").pack(pady=(0, 20))

        self.race_filas = {}
        for clave, titulo, color in (("esp", "Esperado", "gray60"),
                                     ("sin", "Sin Lock", "#c0392b"),
                                     ("con", "Con Lock", VERDE)):
            fila = ctk.CTkFrame(tab, fg_color="transparent")
            fila.pack(fill="x", padx=80, pady=8)
            ctk.CTkLabel(fila, text=titulo, width=120, anchor="w",
                         font=ctk.CTkFont(size=16, weight="bold")).pack(side="left")
            barra = ctk.CTkProgressBar(fila, height=22, progress_color=color)
            barra.set(0)
            barra.pack(side="left", fill="x", expand=True, padx=12)
            valor = ctk.CTkLabel(fila, text="–", width=140, anchor="e",
                                 font=ctk.CTkFont(size=18, weight="bold"))
            valor.pack(side="left")
            self.race_filas[clave] = (barra, valor)

        self.lbl_perdida = ctk.CTkLabel(tab, text="", font=ctk.CTkFont(size=16))
        self.lbl_perdida.pack(pady=16)
        self.btn_race = ctk.CTkButton(tab, text="Ejecutar demostración", command=self._accion_race)
        self.btn_race.pack()
        self.botones.append(self.btn_race)

    def _accion_race(self):
        esperado = 4 * 50_000
        resultado = {}

        def trabajo():
            self._log_hilo("Race condition: ejecutando sin Lock y con Lock...")
            resultado["sin"] = demo_race(False)
            resultado["con"] = demo_race(True)

        def al_terminar():
            for clave, valor in (("esp", esperado), ("sin", resultado["sin"]), ("con", resultado["con"])):
                barra, etiqueta = self.race_filas[clave]
                barra.set(valor / esperado)
                etiqueta.configure(text=f"{valor:,}")
            perdidos = esperado - resultado["sin"]
            self.lbl_perdida.configure(
                text=f"Sin Lock se perdieron {perdidos:,} incrementos ({perdidos / esperado * 100:.1f}%). "
                     "Con Lock el resultado es exacto.")

        self._lanzar(trabajo, al_terminar)

    # ------------------------------------------------------------------ #
    # Pestaña Arquitectura
    # ------------------------------------------------------------------ #
    def _crear_arquitectura(self, tab):
        lienzo = tk.Canvas(tab, bg=FONDO, highlightthickness=0)
        lienzo.pack(fill="both", expand=True, padx=6, pady=6)

        def caja(x, y, ancho, alto, texto, color):
            lienzo.create_rectangle(x, y, x + ancho, y + alto, outline=color, width=3, fill="#2e3a40")
            lienzo.create_text(x + ancho / 2, y + alto / 2, text=texto, fill=TEXTO,
                               font=("Segoe UI", 12, "bold"), justify="center", width=ancho - 16)

        def flecha(x1, y1, x2, y2, color=TEXTO, discontinua=False):
            lienzo.create_line(x1, y1, x2, y2, fill=color, width=2, arrow=tk.LAST,
                               dash=(6, 4) if discontinua else None)

        y, alto, ancho, sep = 160, 90, 180, 55
        x = 40
        xs = []
        textos = (("Hilo productor", AZUL), ("Cola de tareas\n(acotada)", NARANJA),
                  ("Workers 1…N\n(procesos)", VERDE), ("Cola de resultados", NARANJA),
                  ("Agregador\n(hilo principal)", AZUL))
        for texto, color in textos:
            caja(x, y, ancho, alto, texto, color)
            xs.append(x)
            x += ancho + sep
        for i in range(4):
            flecha(xs[i] + ancho, y + alto / 2, xs[i + 1], y + alto / 2)

        caja(xs[2], y + 170, ancho, 70, "Contador compartido\n(protegido con Lock)", "#c0392b")
        flecha(xs[2] + ancho / 2, y + alto, xs[2] + ancho / 2, y + 170, "#c0392b", True)

        lienzo.create_text(40, 40, anchor="w", fill=TEXTO, font=("Segoe UI", 18, "bold"),
                           text="Pipeline productor–consumidor")
        lienzo.create_text(40, 80, anchor="w", fill="#a8b3b8", font=("Segoe UI", 12),
                           text="El productor se bloquea si la cola de tareas está llena (control de flujo). "
                                "Cada worker termina al recibir None (poison pill).")
        lienzo.create_text(40, 460, anchor="w", fill="#a8b3b8", font=("Segoe UI", 12),
                           text="Azul: hilos del proceso principal · Verde: procesos worker · "
                                "Naranja: colas · Rojo: sección crítica")


if __name__ == "__main__":  # necesario para 'spawn' en Windows
    mp.freeze_support()
    App().mainloop()
