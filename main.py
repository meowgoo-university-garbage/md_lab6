import numpy as np
import matplotlib.pyplot as plt
import math
import random
import time
from scipy.stats import mode

def encode(msg):
    bits = []
    for byte in msg.encode("utf-8"):
        for i in range(8):
            bits.append(0 if (byte & (1 << i) == 0) else 1)
    return bits

def decode(bits):
    bs = []
    for i in range(0, len(bits), 8):
        bs.append(0)
        for j in range(0, 8):
            bs[-1] |= bits[i + j] << j
    return str(bytearray(bs), encoding = "utf-8")


def modulate_dsss(chipRate, msg):
    bits = np.repeat(encode(msg), chipRate)

    freqs = np.arange(1, 7)
    ts = np.linspace(0, 1, len(bits), False)
    sins = np.sin(2 * np.pi * freqs[:, np.newaxis] * ts)

    random.seed(42)
    noise = np.array([ random.choice([0, 1]) for _ in bits ])
    modulated = np.bitwise_xor(bits, noise)[np.newaxis, :]

    return (sins + modulated)

def demodulate_dsss(chipRate, signal):
    nfreq, n = signal.shape

    freqs = np.arange(1, 7)
    ts = np.linspace(0, 1, n, False)
    sins = np.sin(2 * np.pi * freqs[:, np.newaxis] * ts)

    signal = np.round(signal - sins).astype(int)

    random.seed(42)
    noise = np.array([ random.choice([0, 1]) for _ in range(n) ])[np.newaxis, :]
    demodulated = np.bitwise_xor(signal, noise)
    demodulated_spread = mode(demodulated, axis = 0, keepdims = False).mode

    bits = []
    for i in range(0, n, chipRate):
        chip_group = demodulated_spread[i:i + chipRate]
        bit = mode(chip_group, keepdims = False).mode
        bits.append(np.clip(bit, 0, 1))

    return decode(bits)




def visualize_signal(signal):
    freqCount, _ = signal.shape
    plt.figure(figsize=(12, 8))

    for i in range(freqCount):
        plt.subplot(freqCount, 1, i + 1)
        plt.plot(signal[i, :])
        plt.title(f"Частота {i + 1}")
        plt.xlabel("Часові слоти")
        plt.ylabel("Значення сигнала")
        plt.grid(True)

    plt.tight_layout()
    plt.show()


def main():
    signal = modulate_dsss(2, "AMONG US SUS")
    text = demodulate_dsss(2, signal)
    print(text)

    visualize_signal(signal)


    print("Hello, World!")

main()
