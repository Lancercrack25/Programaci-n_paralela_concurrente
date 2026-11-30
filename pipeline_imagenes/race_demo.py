"""Demostración de race condition: contador compartido con y sin Lock."""

import multiprocessing as mp


def incrementar(valor, n, usar_lock):
    """Incrementa `valor` n veces, con o sin protección."""
    for _ in range(n):
        if usar_lock:
            with valor.get_lock():  # sección crítica protegida
                valor.value += 1
        else:
            valor.value += 1  # leer-sumar-escribir NO atómico


def demo_race(usar_lock, n_procs=4, n=50_000):
    """Lanza `n_procs` procesos y devuelve el valor final del contador."""
    valor = mp.Value("i", 0)
    procs = [
        mp.Process(target=incrementar, args=(valor, n, usar_lock))
        for _ in range(n_procs)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    return valor.value
