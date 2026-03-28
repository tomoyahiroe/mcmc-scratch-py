import src.randoms as rv
from math import pi, sqrt, exp
from typing import Callable


def calc_expectation_importance_sampling(
    g: Callable, f: Callable, mu: float, sigma: float, n: int, seed: int
):
    """
    Description:
        重点サンプリングで期待値計算をする関数
    Arguments:
        g: 任意の関数形
        f: 確率変数が従う密度関数
        mu: 提案分布（正規分布）の期待値
        sigma: 提案分布（正規分布）の標準偏差
        n: 生成する数
        seed: 乱数シード
    Return:
        E[g(X)]の近似値
    """

    z_list = rv.bm_norm(mu, sigma, n, seed)
    g_list = [g(z) for z in z_list]
    weight = _calc_weight(z_list, f, mu, sigma, n)

    return sum([g_list[i] * weight[i] for i in range(n)]) / n

def _h(x, mu, sigma):
    return (1 / (sqrt(2 * pi) * sigma)) * exp(-((x - mu) ** 2 / (2 * sigma ** 2)))


def _calc_weight(
        z_list, f: Callable, mu: float, sigma: float, n: int
            ):

    weight_f = [f(z) for z in z_list]
    weight_h = [_h(z, mu, sigma) for z in z_list]
    return [weight_f[i] / weight_h[i] for i in range(n)]

def sir(f, mu, sigma, n_proposal, n_resample, seed):
    """
    Description:
        Sampling Importance Resampling 法
    Arguments:
        f: 目標分布の密度関数
        mu: 提案分布（正規分布）の期待値
        sigma: 提案分布の標準偏差
        n_proposal: 提案分布から生成されるサンプルサイズ（N）
        n_resample: リサンプリングで取り出す数（M）
        seed: 乱数シード
    Return:
        fに従う近似サンプル列（長さ M）
    """

    # 提案分布からサンプル生成
    samples = rv.bm_norm(mu, sigma, n_proposal, seed)

    # 重みの計算
    weights = _calc_weight(samples, f, mu, sigma, n_proposal)

    # 重みの正規化
    total = sum(weights)
    normalized_weights = [w / total for w in weights]

    # 正規化重みに従ってリサンプリング
    resampled = _weighted_resample(samples, normalized_weights, n_resample, seed)

    return resampled

def _weighted_resample(samples, weights, m, seed):
    """
    weights を確立とみなして samples から m 個を復元抽出sる
    """
    # 累積分布を作る
    cumulative = []
    s = 0
    for w in weights:
        s = s + w
        cumulative.append(s)
    
    # m 個の一様乱数で復元抽出
    u_list = rv.mt_uniform(0, 1, m, seed + 100)

    result = []
    for u in u_list:
        # u が cumulative のどこに落ちるか探す
        for j in range(len(cumulative)):
            if u <= cumulative[j]:
                result.append(samples[j])
                break

    return result



