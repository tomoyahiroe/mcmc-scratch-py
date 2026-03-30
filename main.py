import modules.randoms as rv
import modules.importance_sampling as impsamp
import matplotlib.pyplot as plt
from math import exp


def main():
    def g(x):
        return x**2

    def f(x):
        return 1 / 2 * exp(-abs(x))

    egx = impsamp.calc_expectation_importance_sampling(g, f, 0, 4, 10000, 3)
    print(egx)

    f_samples = impsamp.sir(f, 0, 1, 1000, 10000, 2026)
    print(f_samples)

    plt.hist(f_samples, bins=50)
    plt.show()


if __name__ == "__main__":
    main()
