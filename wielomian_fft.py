"""
Mnożenie wielomianów z wykorzystaniem algorytmu FFT.

Zadanie:
- Klasa Wielomian (podklasa list) z dodawaniem, odejmowaniem i mnożeniem (FFT).
- Weryfikacja modelu złożoności T ~ N^a * (log2 N)^b.
- Generacja współczynników z rozkładem Benforda (pierwsza cyfra znacząca).

Wymagane pakiety: numpy, scipy, matplotlib
"""

import numpy as np
from numpy.fft import fft, ifft
from scipy.optimize import least_squares
import matplotlib.pyplot as plt
import time
import math


# =============================================================================
# Klasa Wielomian
# =============================================================================

class Wielomian(list):
    """
    Klasa reprezentująca wielomian jako listę współczynników.
    
    Wielomian A(x) = a_0 + a_1*x + a_2*x^2 + ... + a_n*x^n
    jest reprezentowany jako lista [a_0, a_1, a_2, ..., a_n].
    
    Jest to podklasa klasy list.
    """

    def __init__(self, coefficients):
        """
        Inicjalizacja wielomianu.
        
        Args:
            coefficients: lista współczynników [a_0, a_1, ..., a_n]
        """
        super().__init__(coefficients)
        self._trim()

    def _trim(self):
        """
        Usunięcie wiodących zer (zmniejszenie stopnia wielomianu).
        Zachowujemy co najmniej jeden element (wielomian zerowy = [0]).
        """
        while len(self) > 1 and abs(self[-1]) < 1e-15:
            self.pop()

    @property
    def stopien(self):
        """Stopień wielomianu."""
        if len(self) == 1 and abs(self[0]) < 1e-15:
            return 0  # wielomian zerowy
        return len(self) - 1

    def __repr__(self):
        return f"Wielomian({list.__repr__(self)})"

    def __str__(self):
        if len(self) == 0:
            return "0"
        terms = []
        for i, coeff in enumerate(self):
            if abs(coeff) < 1e-15:
                continue
            if i == 0:
                terms.append(f"{coeff:.6g}")
            elif i == 1:
                terms.append(f"{coeff:.6g}*x")
            else:
                terms.append(f"{coeff:.6g}*x^{i}")
        return " + ".join(terms) if terms else "0"

    def __add__(self, other):
        """
        Dodawanie wielomianów.
        Uwaga: dodawanie może prowadzić do zmniejszenia stopnia (skrócenie listy).
        """
        if not isinstance(other, Wielomian):
            other = Wielomian(other)

        # Wyrównanie długości
        n = max(len(self), len(other))
        a = list(self) + [0.0] * (n - len(self))
        b = list(other) + [0.0] * (n - len(other))

        result = [a[i] + b[i] for i in range(n)]
        return Wielomian(result)

    def __sub__(self, other):
        """
        Odejmowanie wielomianów.
        Uwaga: odejmowanie może prowadzić do zmniejszenia stopnia (skrócenie listy).
        """
        if not isinstance(other, Wielomian):
            other = Wielomian(other)

        n = max(len(self), len(other))
        a = list(self) + [0.0] * (n - len(self))
        b = list(other) + [0.0] * (n - len(other))

        result = [a[i] - b[i] for i in range(n)]
        return Wielomian(result)

    def __mul__(self, other):
        """
        Mnożenie wielomianów z wykorzystaniem algorytmu FFT (numpy.fft).
        
        Stopień wyniku = stopień(self) + stopień(other).
        Długość wynikowej listy współczynników = len(self) + len(other) - 1.
        
        Algorytm:
        1. Rozszerzamy oba wielomiany do długości będącej potęgą 2 >= len(self)+len(other)-1
        2. Obliczamy FFT obu ciągów
        3. Mnożymy wyniki element po elemencie
        4. Obliczamy odwrotną FFT
        5. Zaokrąglamy wynik do liczb rzeczywistych
        """
        if not isinstance(other, Wielomian):
            other = Wielomian(other)

        # Długość wyniku splotu
        result_len = len(self) + len(other) - 1

        # Znajdź najmniejszą potęgę 2 >= result_len (optymalne dla FFT)
        n_fft = 1
        while n_fft < result_len:
            n_fft <<= 1

        # Rozszerzenie ciągów zerami do długości n_fft
        a = np.array(list(self) + [0.0] * (n_fft - len(self)))
        b = np.array(list(other) + [0.0] * (n_fft - len(other)))

        # FFT obu ciągów
        fa = fft(a)
        fb = fft(b)

        # Mnożenie w dziedzinie częstotliwości (element po elemencie)
        fc = fa * fb

        # Odwrotna FFT
        c = ifft(fc)

        # Wynik jest rzeczywisty (wielomiany o współczynnikach rzeczywistych)
        result = np.real(c[:result_len]).tolist()

        return Wielomian(result)

    def __neg__(self):
        """Negacja wielomianu."""
        return Wielomian([-c for c in self])

    def __eq__(self, other):
        """Porównanie wielomianów (z tolerancją numeryczną)."""
        if not isinstance(other, Wielomian):
            other = Wielomian(other)
        if len(self) != len(other):
            return False
        return all(abs(a - b) < 1e-10 for a, b in zip(self, other))

    def ewaluacja(self, x):
        """Oblicz wartość wielomianu w punkcie x (schemat Hornera)."""
        result = 0.0
        for coeff in reversed(self):
            result = result * x + coeff
        return result


# =============================================================================
# Generator współczynników z rozkładem Benforda
# =============================================================================

def benford_random(n, rng=None):
    """
    Generuje n losowych liczb o wartościach bezwzględnych z przedziału [0.1, 1],
    gdzie pierwsza cyfra znacząca ma rozkład Benforda,
    a pozostałe 14 cyfr jest generowanych z rozkładem równomiernym.
    
    Rozkład Benforda: P(d) = log10(1 + 1/d) dla d = 1, 2, ..., 9
    
    Strategia:
    - Generujemy mantysę tak, że pierwsza cyfra ma rozkład Benforda.
    - Wartość bezwzględna jest z przedziału [0.1, 1].
    - Znak jest losowy (+/-).
    
    Args:
        n: liczba współczynników do wygenerowania
        rng: generator liczb losowych (numpy)
    
    Returns:
        numpy array o długości n
    """
    if rng is None:
        rng = np.random.default_rng()

    coeffs = np.zeros(n)

    for i in range(n):
        # Pierwsza cyfra znacząca z rozkładem Benforda
        # P(d) = log10(1 + 1/d) dla d = 1,...,9
        # Kumulatywne prawdopodobieństwa
        u = rng.random()
        # Metoda odwrotnej dystrybuanty dla rozkładu Benforda:
        # F(d) = log10(d+1), więc d = floor(10^u) daje rozkład Benforda
        # bo P(D=d) = log10(d+1) - log10(d) = log10(1 + 1/d)
        d = int(10 ** u)  # pierwsza cyfra znacząca (1-9)
        if d < 1:
            d = 1
        if d > 9:
            d = 9

        # Pozostałe 14 cyfr z rozkładem równomiernym
        # Tworzymy liczbę postaci d.XXXXXXXXXXXXXX * 10^(-1)
        # czyli wartość z [0.1, 1.0)
        remaining = rng.integers(0, 10, size=14)
        
        # Składamy liczbę: d.c1c2c3...c14 * 0.1
        # = (d + 0.c1c2c3...c14) * 0.1
        frac = sum(remaining[j] * 10**(-(j+1)) for j in range(14))
        value = (d + frac) * 0.1  # wartość z przedziału [0.1, 1.0)

        # Losowy znak
        sign = 1 if rng.random() < 0.5 else -1
        coeffs[i] = sign * value

    return coeffs


# =============================================================================
# Test mnożenia wielomianów
# =============================================================================

def test_wielomian():
    """Testy poprawności klasy Wielomian."""
    print("=" * 60)
    print("TESTY KLASY WIELOMIAN")
    print("=" * 60)

    # Test 1: Proste mnożenie
    # (1 + 2x)(3 + 4x) = 3 + 4x + 6x + 8x^2 = 3 + 10x + 8x^2
    A = Wielomian([1.0, 2.0])
    B = Wielomian([3.0, 4.0])
    C = A * B
    expected = Wielomian([3.0, 10.0, 8.0])
    print(f"\nTest 1: ({A}) * ({B})")
    print(f"  Wynik:    {C}")
    print(f"  Oczekiw.: {expected}")
    assert C == expected, f"BŁĄD! {list(C)} != {list(expected)}"
    print("  OK!")

    # Test 2: Dodawanie
    # (1 + 2x + 3x^2) + (4 + 5x) = 5 + 7x + 3x^2
    A = Wielomian([1.0, 2.0, 3.0])
    B = Wielomian([4.0, 5.0])
    C = A + B
    expected = Wielomian([5.0, 7.0, 3.0])
    print(f"\nTest 2: ({A}) + ({B})")
    print(f"  Wynik:    {C}")
    print(f"  Oczekiw.: {expected}")
    assert C == expected
    print("  OK!")

    # Test 3: Odejmowanie ze zmniejszeniem stopnia
    # (1 + 2x + 3x^2) - (0 + 0x + 3x^2) = 1 + 2x
    A = Wielomian([1.0, 2.0, 3.0])
    B = Wielomian([0.0, 0.0, 3.0])
    C = A - B
    expected = Wielomian([1.0, 2.0])
    print(f"\nTest 3: ({A}) - ({B})")
    print(f"  Wynik:    {C}")
    print(f"  Oczekiw.: {expected}")
    assert C == expected
    print("  OK! (stopień zmniejszony z 2 do 1)")

    # Test 4: Mnożenie wielomianów wyższego stopnia
    # (1 + x)^4 = 1 + 4x + 6x^2 + 4x^3 + x^4
    A = Wielomian([1.0, 1.0])
    result = A
    for _ in range(3):
        result = result * A
    expected = Wielomian([1.0, 4.0, 6.0, 4.0, 1.0])
    print(f"\nTest 4: (1+x)^4")
    print(f"  Wynik:    {result}")
    print(f"  Oczekiw.: {expected}")
    assert result == expected
    print("  OK!")

    # Test 5: Mnożenie z użyciem losowych współczynników - weryfikacja
    rng = np.random.default_rng(42)
    a_coeffs = rng.random(5)
    b_coeffs = rng.random(4)
    A = Wielomian(a_coeffs.tolist())
    B = Wielomian(b_coeffs.tolist())
    C = A * B

    # Weryfikacja: sprawdzamy wartość wielomianu w kilku punktach
    for x_val in [0.0, 1.0, -1.0, 2.0, 0.5]:
        val_ab = A.ewaluacja(x_val) * B.ewaluacja(x_val)
        val_c = C.ewaluacja(x_val)
        assert abs(val_ab - val_c) < 1e-10, \
            f"BŁĄD w punkcie x={x_val}: A*B={val_ab}, C={val_c}"
    print(f"\nTest 5: Losowe wielomiany stopnia {A.stopien} * {B.stopien}")
    print(f"  Weryfikacja w 5 punktach: OK!")

    print("\n" + "=" * 60)
    print("WSZYSTKIE TESTY PRZESZŁY POMYŚLNIE!")
    print("=" * 60)


# =============================================================================
# Pomiar czasu mnożenia wielomianów i weryfikacja złożoności
# =============================================================================

def measure_multiplication_time(degree, rng, min_time=3.0):
    """
    Mierzy czas mnożenia dwóch wielomianów danego stopnia.
    
    Automatycznie dobiera liczbę powtórzeń, aby czas >= min_time sekund.
    
    Args:
        degree: stopień wielomianów
        rng: generator liczb losowych
        min_time: minimalny czas pomiaru (domyślnie 3 sekundy)
    
    Returns:
        (czas_jednego_mnożenia, liczba_powtórzeń)
    """
    # Generowanie współczynników z rozkładem Benforda
    a_coeffs = benford_random(degree + 1, rng)
    b_coeffs = benford_random(degree + 1, rng)

    A = Wielomian(a_coeffs.tolist())
    B = Wielomian(b_coeffs.tolist())

    # Dobierz liczbę powtórzeń
    # Zacznij od małej liczby i zwiększaj
    n_reps = 10
    while True:
        start = time.perf_counter()
        for _ in range(n_reps):
            _ = A * B
        elapsed = time.perf_counter() - start

        if elapsed >= min_time:
            break
        
        # Oszacuj potrzebną liczbę powtórzeń
        if elapsed > 0:
            n_reps = int(n_reps * (min_time / elapsed) * 1.2) + 1
        else:
            n_reps *= 10

    time_per_mul = elapsed / n_reps
    return time_per_mul, n_reps


def run_benchmark():
    """
    Przeprowadza pomiary czasu mnożenia 20 wielomianów stopnia od 100 do 1000.
    Dopasowuje model T ~ N^a * (log2 N)^b.
    """
    print("\n" + "=" * 60)
    print("POMIAR CZASU MNOŻENIA WIELOMIANÓW (FFT)")
    print("=" * 60)

    rng = np.random.default_rng(2024)

    # 20 wielomianów o stopniach równomiernie rozłożonych od 100 do 1000
    degrees = np.linspace(100, 1000, 20, dtype=int)
    times = []

    print(f"\n{'Stopień N':>10} | {'Czas [s]':>12} | {'Powtórzenia':>12}")
    print("-" * 42)

    for deg in degrees:
        t, n_reps = measure_multiplication_time(int(deg), rng, min_time=3.0)
        times.append(t)
        print(f"{deg:>10d} | {t:>12.6e} | {n_reps:>12d}")

    times = np.array(times)
    N = degrees.astype(float)

    # =========================================================================
    # Dopasowanie modelu: T ~ c * N^a * (log2 N)^b
    # Po zlogarytmowaniu: log(T) = log(c) + a*log(N) + b*log(log2(N))
    # Używamy least_squares z scipy
    # =========================================================================

    print("\n" + "=" * 60)
    print("DOPASOWANIE MODELU: T ~ c * N^a * (log2(N))^b")
    print("=" * 60)

    log2_N = np.log2(N)

    def residuals(params):
        """
        Residua dla least_squares.
        params = [log_c, a, b]
        Model: log(T) = log_c + a*log(N) + b*log(log2(N))
        """
        log_c, a, b = params
        log_T_model = log_c + a * np.log(N) + b * np.log(log2_N)
        log_T_measured = np.log(times)
        return log_T_model - log_T_measured

    # Początkowe przybliżenie: a=1, b=1, c dopasowane
    x0 = [np.log(times[0] / (N[0] * log2_N[0])), 1.0, 1.0]

    result = least_squares(residuals, x0, method='lm')

    log_c_opt, a_opt, b_opt = result.x
    c_opt = np.exp(log_c_opt)

    print(f"\nWyniki dopasowania:")
    print(f"  a = {a_opt:.6f}")
    print(f"  b = {b_opt:.6f}")
    print(f"  c = {c_opt:.6e}")
    print(f"\n  Model: T ≈ {c_opt:.4e} * N^{a_opt:.4f} * (log2(N))^{b_opt:.4f}")
    print(f"\n  Oczekiwane wartości: a ≈ 1, b ≈ 1")
    print(f"  Różnica: |a-1| = {abs(a_opt-1):.4f}, |b-1| = {abs(b_opt-1):.4f}")

    # =========================================================================
    # Wykres
    # =========================================================================

    # Wartości modelu
    N_plot = np.linspace(100, 1000, 200)
    log2_N_plot = np.log2(N_plot)
    T_model_plot = c_opt * N_plot**a_opt * log2_N_plot**b_opt

    T_model_at_data = c_opt * N**a_opt * log2_N**b_opt

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    # Dane pomiarowe
    ax.plot(N, times, 'ro', markersize=8, label='Pomiary czasu mnożenia (FFT)')
    
    # Krzywa dopasowania
    ax.plot(N_plot, T_model_plot, 'b-', linewidth=2,
            label=f'Model: T = c·N$^{{{a_opt:.3f}}}$·(log₂N)$^{{{b_opt:.3f}}}$')

    ax.set_xlabel('Stopień wielomianu N', fontsize=12)
    ax.set_ylabel('Czas jednego mnożenia [s]', fontsize=12)
    ax.set_title('Złożoność czasowa mnożenia wielomianów metodą FFT\n'
                 f'Dopasowanie: a = {a_opt:.4f}, b = {b_opt:.4f}', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # Dodaj tekst z wynikami
    textstr = f'a = {a_opt:.4f}\nb = {b_opt:.4f}\nc = {c_opt:.2e}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=props)

    plt.tight_layout()
    plt.savefig('wielomian_fft_wykres.png', dpi=150, bbox_inches='tight')
    print(f"\nWykres zapisany do: wielomian_fft_wykres.png")
    plt.close()

    return a_opt, b_opt, c_opt


# =============================================================================
# Program główny
# =============================================================================

if __name__ == '__main__':
    # 1. Testy klasy Wielomian
    test_wielomian()

    # 2. Benchmark i dopasowanie modelu
    a, b, c = run_benchmark()

    print("\n" + "=" * 60)
    print("PODSUMOWANIE")
    print("=" * 60)
    print(f"\n  Stała a = {a:.6f}  (oczekiwana: ~1)")
    print(f"  Stała b = {b:.6f}  (oczekiwana: ~1)")
    print(f"  Stała c = {c:.6e}")
    print(f"\n  Model złożoności: T ≈ {c:.4e} · N^{a:.4f} · (log₂N)^{b:.4f}")
    print("\n" + "=" * 60)
