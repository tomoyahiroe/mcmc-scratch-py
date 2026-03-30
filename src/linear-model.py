"""
パラメータについて線形なモデルをMCMC（Gibbs Sampling）で推定する
"""

from dataclasses import dataclass
import numpy as np
import modules.randoms as rv


def main():
    (X, Y) = data_gen()
    n_data = len(Y)
    prior = Prior(b0=np.zeros(3), B0=np.diag(np.full(3, 100)), nu0=2, sigma0_2=1)

    # n_chain = 4
    n_burnin = 100
    n_keep = 100

    sampled_array_beta = np.empty(n_keep)
    sampled_array_sigma2 = np.empty(n_keep)

    # initial state
    sigma2 = 1

    for mc in range(n_burnin + n_keep):
        # sampling beta
        beta_norm_variance = np.linalg.inv(
            (1 / sigma2) * X.T @ X + np.linalg.inv(prior.B0)
        )
        beta_norm_mean = beta_norm_variance * (
            (1 / sigma2) * X.T @ Y + np.linalg.inv(prior.B0) @ prior.b0
        )
        beta = np.array(rv.bm_norm(float(beta_norm_mean[0]),
                                   float(beta_norm_variance[0][0]), 
                                   3, seed=mc))

        # sampling sigma
        sigma2_ig_alpha = (prior.nu0 + n_data) / 2
        rss = (Y - X @ beta).T @ (Y - X @ beta)
        sigma2_ig_beta = (prior.nu0 * prior.sigma0_2 + rss) / 2
        # TODO: 逆ガンマ分布から乱数生成する関数をrandomsに定義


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

    b0: np.ndarray
    B0: np.ndarray
    nu0: float
    sigma0_2: float


def data_gen():
    # 時系列データを生成（自己相関なし）
    year = 300
    month = 12
    n = year * month
    season_coef = [1, 1, 1, 2, 1.4, 1, 1, 1, 1, 1, 1.1, 1.5]  # 季節性を生み出す配列
    # 生成した n 個の正規乱数に季節性を掛ける
    X_ad = np.array(
        [z * season_coef[int(z % len(season_coef))] for z in rv.bm_norm(0, 1, n, 2026)]
    )
    X_ad2 = X_ad**2
    one = np.ones(n)
    X = np.column_stack((one, X_ad, X_ad2))
    epsilon = rv.bm_norm(0, 1, n, 329)
    true_beta = [10000, 3.3, -0.0013]
    Y = np.dot(X, true_beta) + epsilon
    return (X, Y)
