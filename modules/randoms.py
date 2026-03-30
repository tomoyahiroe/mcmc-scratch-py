"""乱数生成関数群"""

from math import sqrt, log, cos, pi


def mt_uniform(low: float, high: float, length: int, seed: int):
    """メルセンヌ・ツイスタで一様乱数を生成する関数"""
    # 1. initialization
    mt = [0] * 624  # 乱数配列624長

    mt[0] = seed & 0xFFFFFFFF  # シードを32ビットで切り詰める
    for i in range(1, 624):
        # mt[i-1] >> 30 は30ビット右にずらしている（2ビットだけ残る）
        # mt[i-1] ^ は排他的論理和
        # 1812433253はビットの拡散性能が優れているらしい
        # i はseed=0の時に全て0とならないようにしている
        # & 0xFFFFFFFF は32ビットに切り詰めている
        mt[i] = (1812433253 * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & 0xFFFFFFFF
    index = 624

    # 2. 状態の更新 (Twist)
    # 624 個の乱数を使い切ったら，状態配列全体を更新する

    def twist():
        """
        mt[i]とmt[i-1]から合成値を生成する
        """
        nonlocal index
        for i in range(624):
            # 上位１ビットと下位３１ビットを結合
            # 最上位ビットが０か１か.
            # １なら，下位３１桁は切り詰められて０になる
            upper_1bit = mt[i] & 0x80000000

            # AND演算で下位３１ビットだけを残すマスク
            # 上位１ビットがどんな値でも０とのAND演算で０になる
            # % 624 はi = 623の時に 624mod624で
            # 配列overflowを回避して0番目に添え字を戻すため
            lower_31bits = mt[(i + 1) % 624] & 0x7FFFFFFF

            # 合成
            x = upper_1bit | lower_31bits

            # ３１ビットのxAを生成？
            xA = x >> 1
            # もし x の最下位ビットが１なら
            if (x & 0x00000001) == 1:
                xA = xA ^ 0x9908B0DF  # 定数 a

            mt[i] = mt[(i + 397) % 624] ^ xA
        index = 0

    def extract_number():
        nonlocal index
        if index >= 624:
            twist()

        y = mt[index]
        y = y ^ (y >> 11)
        y = y ^ ((y << 7) & 0x9D2C5680)
        y = y ^ ((y << 15) & 0xEFC60000)
        y = y ^ (y >> 18)

        index = index + 1
        return y & 0xFFFFFFFF

    results = []
    for _ in range(length):
        r = extract_number() / 4294967296.0  # [0, 1) に変換
        results.append(low + (high - low) * r)  # スケーリング

    return results


def bm_norm(mu: float, sigma: float, length: int, seed: int):
    """Box-Muller 法による正規乱数生成関数"""
    u1_list = mt_uniform(0, 1, length, seed)
    u2_list = mt_uniform(0, 1, length, seed + 1)  # 別のseed で独立な系列に

    results = []
    for i in range(length):
        u1 = u1_list[i]
        u2 = u2_list[i]

        # 変換
        z = sqrt(-2 * log(u1)) * cos(2 * pi * u2)

        # スケーリング
        results.append(mu + sigma * z)

    return results
