"""
パラメータについて線形なモデルをMCMC（Gibbs Sampling）で推定する
"""

from typeguard import typechecked
from jaxtyping import Float
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
import tensorflow_probability as tfp
import time
from bokeh.plotting import figure, show
# import modules.randoms as rv


def main():
    rs = np.random.RandomState(20260402)
    tfd = tfp.distributions
    (X, Y) = data_gen(rs)
    K = X.shape[1]  # number of variables
    n_data = len(Y)
    prior = Prior(b0=np.zeros((3, 1)), B0=np.diag(np.full(3, 100)), nu0=2, sigma0_2=1)

    # n_chain = 4
    n_burnin = 100
    n_keep = 100

    post_beta = np.empty((n_burnin + n_keep, *prior.b0.shape))
    post_sigma2 = np.empty((n_burnin + n_keep, 1))

    # frequently used matrices
    B0_inv = np.linalg.inv(prior.B0)
    B0_inv_b0 = B0_inv @ prior.b0

    # initial state
    sigma2 = 1

    for mc in range(n_burnin + n_keep):
        # sampling beta
        cov = np.linalg.inv((1 / sigma2) * X.T @ X + B0_inv)
        mean = cov @ ((1 / sigma2) * X.T @ Y + B0_inv_b0)
        beta = np.random.multivariate_normal(mean.flatten(), cov, 1).T.reshape(K, 1)
        post_beta[mc] = beta

        # sampling sigma
        concentration = (prior.nu0 + n_data) / 2
        rss = (Y - X @ beta).T @ (Y - X @ beta)
        scale = (prior.nu0 * prior.sigma0_2 + rss) / 2
        igd = tfd.InverseGamma(concentration=concentration, scale=scale)
        sigma2 = igd.sample(1).numpy().reshape(1)
        post_sigma2[mc] = sigma2

    print(f"posterior mean (beta): {post_beta.mean(axis=0)}")
    print(f"posterior mean (sigma2): {post_sigma2.mean()}")

    s2_flat = post_sigma2.flatten()
    p = figure(title="Trace Plot", x_axis_label="Iteration", y_axis_label="Value")
    p.line(np.arange(len(s2_flat)).tolist(), s2_flat, color="navy", alpha=0.5)
    show(p)


@typechecked
@dataclass
class Prior:
    """
    Description:
        線形回帰モデルの準共役事前分布として，係数ベクトルβは正規分布
        N(b0, B0)，誤差項の分散σ^2は逆ガンマ分布IG(nu0/2, nu0*sigma0_2/2)
        に従うとする．
    Params:
        b0: 係数ベクトルの平均パラメータのベクトル
        B0: 係数ベクトルの分散共分散行列（体格行列）
        nu0: σ^2 の形状パラメータの一部
        sigma0_2: σ-2 の尺度パラメータの一部
    """

    b0: Float[np.ndarray, "K 1"]
    B0: Float[np.ndarray, "K K"]
    nu0: float
    sigma0_2: float


def data_gen(
    rs: np.random.RandomState,
) -> tuple[Float[np.ndarray, "N K"], Float[np.ndarray, "N 1"]]:
    # 時系列データを生成（自己相関なし）
    year = 300
    month = 12
    n = year * month
    season_coef = [1, 1, 1, 2, 1.4, 1, 1, 1, 1, 1, 1.1, 1.5]  # 季節性を生み出す配列
    # 生成した n 個の正規乱数に季節性を掛ける
    X_ad = np.array(
        [
            z * season_coef[int(i % len(season_coef))]
            for i, z in enumerate(rs.normal(0, 1, n))
        ]
    )
    X_ad2 = X_ad**2
    one = np.ones(n)
    X = np.column_stack((one, X_ad, X_ad2))
    epsilon = rs.normal(0, 1, n)
    true_beta = [10000, 3.3, -0.0013]
    Y = np.dot(X, true_beta) + epsilon
    Y = Y.reshape(n, 1)
    return (X, Y)


if __name__ == "__main__":
    start = time.perf_counter()
    main()
    end = time.perf_counter()
    print(f"Run time: {end - start:.6f} second")
