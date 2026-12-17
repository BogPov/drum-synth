#!/usr/bin/env python3
"""
Генератор 5 тестовых барабанов по чистой модальной модели.

Параметры подобраны по типичным размерам и частотам:
- радиусы в метрах (дюймы / 39.37)
- ρ ≈ 0.22–0.30 кг/м² (Mylar)
- T из целевой основной частоты f01 ≈ 0.3827 * c / a
- γ подобран для реалистичной длительности
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drum_modal_pure import synthesize
from scipy.io import wavfile


def f0_to_T(f0, a, rho):
    """T из целевой f01. j01 ≈ 2.4048, f01 = c * j01 / (2π a) ≈ 0.3827 * c / a"""
    c = f0 * a / 0.3827
    T = c * c * rho
    return T, c


# 5 барабанов: (имя, описание, a, f0, rho, gamma, sigma, f_strength, max_m, max_n, impact_offset)
DRUMS = [
    # Малый барабан
    ("test_snare_14", "Snare 14\" tight ≈220 Hz",
     0.178, 220, 0.26, 32.0, 0.016, 4.5, 6, 5, 0.0),

    # Том
    ("test_tom_12", "Rack tom 12\" ≈160 Hz",
     0.152, 160, 0.24, 14.0, 0.018, 3.8, 5, 5, 0.0),

    # Бас-барабан
    ("test_kick_20", "Kick 20\" ≈48 Hz",
     0.254, 48, 0.28, 6.5, 0.035, 5.5, 4, 5, 0.0),

    # Флор-том
    ("test_floor_16", "Floor tom 16\" ≈85 Hz",
     0.203, 85, 0.25, 9.0, 0.022, 4.2, 5, 5, 0.0),

    # Яркий том / конга-подобный
    ("test_tom_10_bright", "Bright tom 10\" ≈210 Hz",
     0.127, 210, 0.22, 16.0, 0.014, 3.5, 6, 5, 0.012),
]


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    print("Генерация 5 тестовых барабанов (чистая модальная модель)\n")
    print(f"{' Имя':<22} {'f0':>6} {'a':>7} {'ρ':>6} {'T':>8} {'c':>7} {'γ':>6}")
    print("-" * 70)

    for name, desc, a, f0, rho, gamma, sigma, f_str, mm, mn, offset in DRUMS:
        T, c = f0_to_T(f0, a, rho)
        print(f"{name:<22} {f0:6.0f} {a:7.3f} {rho:6.2f} {T:8.0f} {c:7.1f} {gamma:6.1f}")

        pcm, sr = synthesize(
            gamma=gamma,
            T=T,
            rho=rho,
            f_strength=f_str,
            duration=2.2,
            sr=44100,
            radius=a,
            max_m=mm,
            max_n=mn,
            sigma=sigma,
            alpha=0.72,
            point_r=a * 0.35,
            point_theta=0.0,
            impact_offset=offset,
        )

        out_path = os.path.join(out_dir, f"{name}.wav")
        wavfile.write(out_path, sr, pcm)
        print(f"  → {out_path}")

    print("\nГотово. Создано 5 WAV-файлов (16 бит / 44.1 кГц).")


if __name__ == "__main__":
    main()
