import numpy as np
import matplotlib.pyplot as plt
import math
import random
import time
from scipy.stats import mode
import difflib

def encode(msg):
    bits = []
    for byte in msg.encode("ascii"):
        for i in range(8):
            bits.append(0 if (byte & (1 << i) == 0) else 1)
    return bits

def decode(bits):
    bs = []
    for i in range(0, len(bits), 8):
        bs.append(0)
        for j in range(0, 8):
            bs[-1] |= bits[i + j] << j
    return bytearray(bs).decode("ascii", errors = "replace")

def collectBits(chipRate, spread):
    bits = []
    for i in range(0, len(spread), chipRate):
        chip_group = spread[i:i + chipRate]
        bit = mode(chip_group, keepdims = False).mode
        bits.append(np.clip(bit, 0, 1))
    return bits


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

    return collectBits(chipRate, demodulated_spread)


def modulate_fhss(chipRate, msg):
    bits = np.repeat(encode(msg), chipRate)

    freqs = np.arange(1, 7)
    ts = np.linspace(0, 1, len(bits), False)
    sins = np.sin(2 * np.pi * freqs[:, np.newaxis] * ts)

    random.seed(42)
    freqIndexes = np.array([ random.randint(0, len(freqs) - 1) for _ in bits ])
    sins[freqIndexes, np.arange(len(bits))] += bits
    return sins

def demodulate_fhss(chipRate, signal):
    nfreq, n = signal.shape

    freqs = np.arange(1, 7)
    ts = np.linspace(0, 1, n, False)
    sins = np.sin(2 * np.pi * freqs[:, np.newaxis] * ts)

    signal = np.round(signal - sins).astype(int)

    random.seed(42)
    freqIndexes = np.array([ random.randint(0, len(freqs) - 1) for _ in range(n) ])
    demodulated_spread = signal[freqIndexes, np.arange(n)]

    return collectBits(chipRate, demodulated_spread)



def modulate_thss(chipRate, msg):
    bits = np.array(encode(msg))

    freqs = np.arange(1, 7)
    ts = np.linspace(0, 1, len(bits) * chipRate, False)
    sins = np.sin(2 * np.pi * freqs[:, np.newaxis] * ts)

    random.seed(42)
    chipIndexes = np.array([ random.randint(0, chipRate - 1) for _ in bits ])

    for i in range(len(bits)):
        sins[:, i * chipRate + chipIndexes[i]] += bits[i]

    return sins

def demodulate_thss(chipRate, signal):
    nfreq, n = signal.shape

    freqs = np.arange(1, 7)
    ts = np.linspace(0, 1, n, False)
    sins = np.sin(2 * np.pi * freqs[:, np.newaxis] * ts)

    signal = np.round(signal - sins).astype(int)

    random.seed(42)
    chipIndexes = np.array([ random.randint(0, chipRate - 1) for _ in range(n // chipRate) ])

    bits = []
    for i in range(n // chipRate):
        bit = mode(signal[:, i * chipRate + chipIndexes[i]], keepdims = False).mode
        bits.append(np.clip(bit, 0, 1))

    return bits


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


def restoration_ratio(a, b):
    m, n = len(a), len(b)
    dp = list(range(n + 1))

    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i

        for j in range(1, n + 1):
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))

    return 1 - dp[n] / max(m, n)

def main():
    noises = np.linspace(0.1, 1.0, 100)

    methods = [
        ("DSSS", modulate_dsss, demodulate_dsss),
        ("FHSS", modulate_fhss, demodulate_fhss),
        ("THSS", modulate_thss, demodulate_thss),
    ]

    text = "AMONG US SUS HELLO EVERYNYAN"
    for (name, modulate, demodulate) in methods:
        print("===========================")
        print(name)
        print(text)
        print("===========================")
        for n in noises:
            signal = modulate(2, text)
            signal += np.random.normal(0, n, signal.shape)
            restored = demodulate(2, signal)

            unchangedRatio = restoration_ratio(encode(text), restored)

            restored = decode(restored)

            unchangedRatioAscii = restoration_ratio(text, restored)

            restored = restored.replace("\n", " ")
            restored = restored.replace("\r", " ")
            restored = restored.replace("\v", " ")
            restored = restored.replace("\f", " ")
            restored = restored.replace("\x1b", " ")

            print(f"{n:>8.2f} {unchangedRatio*100:>6.2f}% {unchangedRatioAscii*100:>6.2f}% | {restored}")

main()
