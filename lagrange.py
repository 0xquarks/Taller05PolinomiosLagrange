import matplotlib.pyplot as plt
import numpy as np


def lagrange(xs, ys, x):
  n = len(xs)
  P = 0.0
  for k in range(n):
    L = 1.0
    for i in range(n):
      if i != k:
        L = L * (x - xs[i]) / (xs[k] - xs[i])
    P = P + ys[k] * L
  return P


def f_runge(x):
  return 1.0 / (1.0 + x**2)


def parte_b():
  print("Verificación:", f"{lagrange([1, 2, 3], [1, 2, 2], 2.5):.6f}")
  print("P(2) con [1, 4, 9]:", f"{lagrange([1, 4, 9], [1, 2, 3], 2):.6f}")

  for nodos in [[1, 4, 9, 16], [0, 1, 4, 9], [1, 2.25, 4]]:
    xs = np.array(nodos)
    err = abs(np.sqrt(2) - lagrange(xs, np.sqrt(xs), 2))
    print(f"Error |sqrt(2)-P(2)| con {nodos}: {err:.6f}")


def parte_c():
  nodos = np.array([1, 4, 9])
  ys = np.sqrt(nodos)
  x1 = np.linspace(0, 10, 400)

  plt.figure(figsize=(12, 5))

  plt.subplot(1, 2, 1)
  plt.plot(x1, lagrange(nodos, [1, 0, 0], x1), label=r"$L_0(x)$")
  plt.plot(x1, lagrange(nodos, [0, 1, 0], x1), label=r"$L_1(x)$")
  plt.plot(x1, lagrange(nodos, [0, 0, 1], x1), label=r"$L_2(x)$")
  plt.scatter(nodos, [1, 1, 1], color="black", zorder=5, label="Valor 1 en su nodo")
  plt.scatter(nodos, [0, 0, 0], color="gray", zorder=5, label="Valor 0 en otros nodos")
  plt.title("Gráfica 1(a): Polinomios base L0, L1, L2")
  plt.xlabel("x")
  plt.ylabel("L_k(x)")
  plt.legend(loc="upper left")
  plt.grid(True)

  plt.subplot(1, 2, 2)
  plt.plot(x1, np.sqrt(x1), label=r"$f(x) = \sqrt{x}$")
  plt.plot(x1, lagrange(nodos, ys, x1), "--", label="Polinomio Lagrange (1, 4, 9)")
  plt.plot(x1, lagrange([1, 4], [1, 2], x1), ":", label="Recta por (1, 1) y (4, 2)")
  plt.scatter(nodos, ys, color="red", zorder=5, label="Datos (1, 1), (4, 2), (9, 3)")
  plt.title(r"Gráfica 1(b): $\sqrt{x}$, Lagrange y recta")
  plt.xlabel("x")
  plt.ylabel("y")
  plt.legend(loc="upper left")
  plt.grid(True)

  plt.tight_layout()
  plt.savefig("grafica_1.png", dpi=300)
  plt.close()

  x2 = np.linspace(-5, 5, 1001)
  f = f_runge(x2)

  plt.figure(figsize=(10, 6))
  plt.plot(x2, f, label=r"$f(x) = \frac{1}{1+x^2}$")
  for n in [4, 8, 12]:
    xs = np.linspace(-5, 5, n + 1)
    P = lagrange(xs, f_runge(xs), x2)
    err = np.max(np.abs(f - P))
    print(f"Error equiespaciados n={n}: {err:.4f}")
    plt.plot(x2, P, label=f"Equiespaciados n={n}")
    if n == 12:
      plt.scatter(xs, f_runge(xs), zorder=5, label="Nodos n=12")

  n_c = 12
  k = np.arange(n_c + 1)
  xs_c = 5 * np.cos((2 * k + 1) * np.pi / (2 * (n_c + 1)))
  P_c = lagrange(xs_c, f_runge(xs_c), x2)
  print(f"Error Chebyshev n=12: {np.max(np.abs(f - P_c)):.4f}")
  plt.plot(x2, P_c, "--", label="Chebyshev n=12")
  plt.ylim(-4, 2)
  plt.title("Gráfica 2: Fenómeno de Runge")
  plt.xlabel("x")
  plt.ylabel("y")
  plt.legend()
  plt.grid(True)
  plt.savefig("grafica_2.png", dpi=300)
  plt.close()


if __name__ == "__main__":
  parte_b()
  parte_c()
