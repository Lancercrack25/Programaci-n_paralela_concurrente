"""Pruebas mínimas de correctitud (unittest; también corren con pytest)."""

import os
import tempfile
import unittest

import numpy as np

from pipeline_imagenes import (
    ejecutar_paralelo,
    ejecutar_secuencial,
    generar_dataset,
    listar_imagenes,
)
from pipeline_imagenes.procesamiento import BINS, calcular_bordes
from pipeline_imagenes.race_demo import demo_race


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.datos = os.path.join(cls.tmp.name, "datos")
        generar_dataset(12, 64, cls.datos)
        cls.rutas = listar_imagenes(cls.datos)
        cls.hist_seq = ejecutar_secuencial(cls.rutas, os.path.join(cls.tmp.name, "seq"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_dataset_generado(self):
        self.assertEqual(len(self.rutas), 12)

    def test_calcular_bordes_forma_y_tipo(self):
        bordes = calcular_bordes(np.random.rand(32, 32).astype(np.float32) * 255)
        self.assertEqual(bordes.shape, (32, 32))
        self.assertEqual(bordes.dtype, np.uint8)

    def test_histograma_suma_todos_los_pixeles(self):
        self.assertEqual(self.hist_seq.sum(), 12 * 64 * 64)
        self.assertEqual(len(self.hist_seq), BINS)

    def test_paralelo_igual_a_secuencial(self):
        for n in (1, 2, 4):
            salida = os.path.join(self.tmp.name, f"par{n}")
            hist, procesadas = ejecutar_paralelo(self.rutas, n, salida)
            self.assertTrue(np.array_equal(hist, self.hist_seq), f"{n} workers")
            self.assertEqual(procesadas, len(self.rutas))  # el Lock no pierde cuentas
            self.assertEqual(len(os.listdir(salida)), len(self.rutas))

    def test_workers_invalidos(self):
        with self.assertRaises(ValueError):
            ejecutar_paralelo(self.rutas, 0, os.path.join(self.tmp.name, "x"))

    def test_contador_con_lock_es_exacto(self):
        self.assertEqual(demo_race(True, n_procs=4, n=5_000), 4 * 5_000)


if __name__ == "__main__":
    unittest.main()
