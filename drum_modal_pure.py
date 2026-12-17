#!/usr/bin/env python3
"""
Модальный синтез звука удара по круглой мембране.
Реализация строго по математической модели из drum_membrane_model_max.pdf

Уравнение:
    ∂²u/∂t² + 2γ ∂u/∂t = c² ∇²u

Решение:
    разложение по модам Бесселя J_m(k_mn r) cos/sin(mθ),
    каждая мода — затухающий осциллятор с аналитическим решением
    при нулевом начальном смещении:
        q(t) = (V / ω_d) exp(-γ t) sin(ω_d t)

Сигнал:
    s(t) = α V(t) + (1-α) v_point(t)
    где V(t) — объёмная скорость (только осесимметричные моды m=0),
    v_point — скорость в выбранной точке мембраны.
"""

import argparse
import numpy as np
from scipy.special import jn_zeros, jv
from scipy.io import wavfile


def compute_bessel_zeros(max_m, max_n):
    """Положительные корни J_m(x)=0, m=0..max_m-1, n=1..max_n."""
    zeros = {}
    for m in range(max_m):
        zeros[m] = jn_zeros(m, max_n)
    return zeros


def project_initial_velocity(v0_func, m, k, a, kind="cos", n_r=100, n_th=80):
    """
    Начальная скорость моды ˙A_mn(0) или ˙B_mn(0) по формуле (7):
    ε_m / (π a² [J_{m+1}(j)]²) * ∬ v0 J_m(k r) {cos|sin}(mθ) r dr dθ
    kind: "cos" или "sin"
    """
    jmn = k * a
    j_next = jv(m + 1, jmn)
    Nr = (a ** 2 / 2.0) * (j_next ** 2)

    N_theta = 2 * np.pi if m == 0 else np.pi

    rs = np.linspace(0, a, n_r)
    ths = np.linspace(0, 2 * np.pi, n_th, endpoint=False)
    dr = rs[1] - rs[0]
    dth = ths[1] - ths[0]

    R, TH = np.meshgrid(rs, ths, indexing="ij")
    dA = R * dr * dth

    phi = jv(m, k * R)
    if m > 0:
        ang = np.cos(m * TH) if kind == "cos" else np.sin(m * TH)
        phi = phi * ang

    v0 = v0_func(R, TH)
    proj = np.sum(v0 * phi * dA)

    if Nr < 1e-30:
        return 0.0
    return proj / (Nr * N_theta)


def synthesize(
    gamma,
    T,
    rho,
    f_strength,
    duration=2.0,
    sr=44100,
    radius=0.2,
    max_m=6,
    max_n=5,
    sigma=0.025,
    alpha=0.75,
    point_r=0.0,
    point_theta=0.0,
    impact_offset=0.0,
):
    """
    Чистый модальный синтез по модели из PDF.

    Параметры:
        gamma       — коэффициент затухания γ (1/с)
        T           — натяжение (Н/м)
        rho         — поверхностная плотность (кг/м²)
        f_strength  — амплитуда начальной скорости удара (м/с), масштабируется
        radius      — радиус мембраны a (м)
        alpha       — вес объёмной скорости в сигнале [0.6..0.85]
        point_r, point_theta — точка регистрации скорости
        impact_offset — смещение центра удара от оси (м), 0 = строго по центру
    """
    c = np.sqrt(T / rho)
    zeros = compute_bessel_zeros(max_m, max_n)

    # Начальная скорость удара: гауссиан (осесимметричный или со смещением)
    def v0_func(R, TH):
        # Смещение удара вдоль оси x
        x = R * np.cos(TH)
        y = R * np.sin(TH)
        r_imp = np.sqrt((x - impact_offset) ** 2 + y ** 2)
        return f_strength * np.exp(-(r_imp ** 2) / (2 * sigma ** 2))

    n_samples = int(duration * sr)
    t = np.arange(n_samples) / sr

    # Собираем моды
    modes_A = []  # (omega_d, gamma, V0, J_at_point, C_n or 0)
    modes_B = []  # для несимметричных (если impact_offset != 0)

    for m in range(max_m):
        for n_idx, jmn in enumerate(zeros[m]):
            k = jmn / radius
            omega0 = c * k
            omega_d = np.sqrt(max(omega0**2 - gamma**2, 1e-8))

            # Проекция на cos-моду
            V_A = project_initial_velocity(v0_func, m, k, radius, kind="cos")
            # Проекция на sin-моду
            V_B = 0.0
            if impact_offset > 1e-6 and m > 0:
                V_B = project_initial_velocity(v0_func, m, k, radius, kind="sin")

            # Значение радиальной функции в точке наблюдения
            J_point = jv(m, k * point_r)

            # Коэффициент объёмной скорости Cn только для m=0
            Cn = 0.0
            if m == 0:
                # Cn = 2π a² J1(j0n) / j0n
                J1 = jv(1, jmn)
                Cn = 2 * np.pi * (radius ** 2) * J1 / jmn

            if abs(V_A) > 1e-12 or abs(V_B) > 1e-12:
                modes_A.append((omega_d, gamma, V_A, J_point, Cn, m))
                if abs(V_B) > 1e-12:
                    modes_B.append((omega_d, gamma, V_B, J_point, m))

    # Синтез
    V_volume = np.zeros(n_samples)      # объёмная скорость
    v_point = np.zeros(n_samples)       # скорость в точке

    for omega_d, g, V0, J_pt, Cn, m in modes_A:
        if omega_d < 1e-6:
            continue
        # q(t) = (V0 / ω_d) exp(-γt) sin(ω_d t)
        # ˙q(t) нужна для скорости
        # ˙q(t) = V0 exp(-γt) [ cos(ω_d t) - (γ/ω_d) sin(ω_d t) ]
        env = np.exp(-g * t)
        sin_term = np.sin(omega_d * t)
        cos_term = np.cos(omega_d * t)
        q_dot = V0 * env * (cos_term - (g / omega_d) * sin_term)

        # Вклад в скорость в точке (cos-часть)
        if m == 0:
            v_point += J_pt * q_dot
        else:
            v_point += J_pt * np.cos(m * point_theta) * q_dot

        # Вклад в объёмную скорость (только m=0)
        if m == 0:
            V_volume += Cn * q_dot

    # Sin-моды (если есть)
    for omega_d, g, V0, J_pt, m in modes_B:
        env = np.exp(-g * t)
        sin_term = np.sin(omega_d * t)
        cos_term = np.cos(omega_d * t)
        q_dot = V0 * env * (cos_term - (g / omega_d) * sin_term)
        v_point += J_pt * np.sin(m * point_theta) * q_dot

    # Итоговый сигнал
    signal = alpha * V_volume + (1.0 - alpha) * v_point

    # Нормализация
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = signal / peak * 0.95
    signal = np.clip(signal, -1.0, 1.0)
    pcm = np.int16(signal * 32767)
    return pcm, sr


def main():
    parser = argparse.ArgumentParser(
        description="Модальный синтез удара по круглой мембране (чистая модель по PDF)"
    )
    parser.add_argument("--gamma", type=float, required=True, help="γ, 1/с")
    parser.add_argument("--T", type=float, required=True, help="Натяжение T, Н/м")
    parser.add_argument("--rho", type=float, required=True, help="Плотность ρ, кг/м²")
    parser.add_argument("--f", type=float, required=True, help="Амплитуда начальной скорости удара")
    parser.add_argument("--radius", type=float, default=0.2, help="Радиус a, м")
    parser.add_argument("--duration", type=float, default=2.0, help="Длительность, с")
    parser.add_argument("--alpha", type=float, default=0.75, help="Вес объёмной скорости α")
    parser.add_argument("--sigma", type=float, default=0.025, help="Ширина удара, м")
    parser.add_argument("--modes_m", type=int, default=6, help="Макс. m")
    parser.add_argument("--modes_n", type=int, default=5, help="Число n")
    parser.add_argument("-o", "--output", type=str, default="drum.wav", help="Выходной WAV")
    args = parser.parse_args()

    print(f"c = {np.sqrt(args.T / args.rho):.2f} м/с")
    print(f"ω01 ≈ {np.sqrt(args.T / args.rho) * 2.4048 / args.radius / (2*np.pi):.1f} Гц")

    pcm, sr = synthesize(
        gamma=args.gamma,
        T=args.T,
        rho=args.rho,
        f_strength=args.f,
        duration=args.duration,
        sr=44100,
        radius=args.radius,
        max_m=args.modes_m,
        max_n=args.modes_n,
        sigma=args.sigma,
        alpha=args.alpha,
    )

    wavfile.write(args.output, sr, pcm)
    print(f"Сохранено: {args.output}  ({sr} Hz, 16-bit, {len(pcm)/sr:.2f} с)")


if __name__ == "__main__":
    main()
