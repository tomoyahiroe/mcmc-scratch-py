import modules.randoms as rv
import modules.importance_sampling as impsamp
from math import exp, gamma  # ガンマ分布ではなくガンマ関数


def ig(alpha: float, beta: float, length: int, seed: int):
    # def ig_df(x): return (beta**alpha)*x**(-alpha-1)/gamma(alpha) * exp(-beta/x)
    # TODO: このファイルを消してrandoms.py にガンマ分布を直接生成する関数を定義
    return
