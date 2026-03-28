import src.randoms as rv
import matplotlib.pyplot as plt

def main():
    rv_uni = rv.mt_uniform(0, 1, 10000, 329)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 時系列プロット
    axes[0].plot(rv_uni, markersize=1)
    axes[0].set_title("Time Series")
    axes[0].set_xlabel("index")
    axes[0].set_ylabel("value")

    # ヒストグラム
    axes[1].hist(rv_uni, bins=50)
    axes[1].set_title("Histogram")
    axes[1].set_xlabel("value")
    axes[1].set_ylabel("frequency")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
