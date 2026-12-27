# -*- coding: utf-8 -*-
"""
PROJE C - Su altı optik haberleşme: alıcı merceği
=================================================
Sudan gelen ışığı 10x10 mm'lik dedektöre toplayan dört küresel mercek.
Yüzey değerleri Zemax dosyasından alındı: 03_optik_tasarim/alici_mercek.ZOS

Bu dosya ışınları merceklerden tek tek geçirir ve üç soruya bakar:
  1) Suda 12 dereceye kadar gelen ışığın ne kadarı dedektöre düşüyor?  (C-SYS-034)
  2) 0 ile 40 derece arasında sonuç değişiyor mu?                      (C-SYS-038)
  3) Üretim ve montaj hataları sonucu ne kadar bozuyor?

Çalıştırma: python alici_mercegi.py     Çıktılar: sonuclar_C3/ klasörü
"""
import csv
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# 1. GİRDİLER   [Z] Zemax dosyasından   [K] kaynaktan   [V] varsayım     uzunluklar mm
# ---------------------------------------------------------------------------
N_SU = 1.34
LAMBDALAR = (0.510, 0.525, 0.540)       # [Z] dalga boyu [mikrometre]
DEDEKTOR = 10.0                         # [K] Hamamatsu S8664-1010 kenarı
YARI_DURAK = 12.5                       # [Z] 25 mm açıklık
HEDEF = 0.95                            # C-SYS-034

# [Z] (eğrilik 1/mm, sonraki yüzeye uzaklık, malzeme, yarı açıklık)
YUZEYLER = [
    (0.0, 12.0, "N-BK7", 16.17), (0.0, 2.0, "hava", 13.93),                  # basınç camı
    (0.0, 3.0, "N-BK7", 13.35), (0.0, 1.0, "hava", 12.79),                   # filtre
    (0.0, 0.5, "hava", 12.5),                                                # durak
    (0.027223013, 4.02223103, "N-LASF44", 13.377), (0.0, 6.24483552, "hava", 13.333),
    (-0.0521272471, 12.0000537, "N-LASF44", 13.285), (-0.0388072735, 1.23428365, "hava", 17.209),
    (0.0292509829, 12.000023, "N-LASF44", 17.114), (0.0, 0.767254966, "hava", 15.240),
    (0.0574651262, 12.0001057, "N-LASF44", 12.327), (0.0523890468, 2.99979282, "hava", 6.691)]
ILK_MERCEK = 5                          # merceklerin başladığı yüzey

SELLMEIER = {                           # [K] SCHOTT kataloğu
    "N-LASF44": ((1.78897105, 0.38675867, 1.30506243), (0.00872506277, 0.0308085023, 92.7743824)),
    "N-BK7": ((1.03961212, 0.231792344, 1.01046945), (0.00600069867, 0.0200179144, 103.560653))}
GENLESME = {"N-LASF44": 6.2e-6, "N-BK7": 7.1e-6, "hava": 23e-6}   # [K] cam; hava aralığı alüminyum gövdeyle uzar
DNDT = 6e-6                             # [V] camın kırılma indisi değişimi [1/°C]; etkisi çok küçük

# [V] Tolerans sınıfları: her değer +/- sınır, düzgün dağılım
#   R: yarıçap oranı, t: kalınlık, aralik: hava aralığı, kayma: merceğin yana kayması, egim: derece,
#   n: kırılma indisi, ded: dedektörün yana kayması, odak: dedektörün ileri-geri kayması
TOLERANS = {
    "Ticari": dict(R=0.005, t=0.10, aralik=0.10, kayma=0.10, egim=0.10, n=0.0010, ded=0.10, odak=0.10),
    "Hassas": dict(R=0.002, t=0.05, aralik=0.05, kayma=0.05, egim=0.05, n=0.0005, ded=0.05, odak=0.05)}


def indis(cam, lam):
    if cam == "hava":
        return 1.0
    L = lam ** 2
    return math.sqrt(1 + sum(b * L / (L - c) for b, c in zip(*SELLMEIER[cam])))


# ---------------------------------------------------------------------------
# 2. IŞIN İZLEME
# ---------------------------------------------------------------------------
def dik_aci(su_derece):
    """Sudaki açı -> pencereden sonra havadaki açı (Snell)."""
    return math.degrees(math.asin(N_SU * math.sin(math.radians(su_derece))))


def demet(su_derece, yon, n, rng):
    """Durağı düzgün dolduran paralel ışın demeti. yon: ışığın geldiği taraf [derece]."""
    a, f0 = math.radians(dik_aci(su_derece)), math.radians(yon)
    u = np.array([math.sin(a) * math.cos(f0), math.sin(a) * math.sin(f0), math.cos(a)])
    r, f = YARI_DURAK * np.sqrt(rng.random(n)), 2 * math.pi * rng.random(n)
    return np.column_stack([r * np.cos(f), r * np.sin(f), np.zeros(n)]), np.tile(u, (n, 1))


def izle(x, u, lam, yuzeyler=None, hata=None, dn=0.0, yol=False):
    """Duraktan dedektöre. hata: {mercek no: (dx, dy, eğim_x, eğim_y, dn)}. Dönen: dedektördeki yerler."""
    y, hata = YUZEYLER if yuzeyler is None else yuzeyler, hata or {}
    n1, z, noktalar = 1.0, y[4][1], [x]
    x = x.copy()
    z0 = 0.0
    for k in range(ILK_MERCEK, len(y)):
        c, t, cam, _ = y[k]
        no = (k - ILK_MERCEK) // 2
        dx, dy, ex, ey, dnm = hata.get(no, (0, 0, 0, 0, 0))
        if (k - ILK_MERCEK) % 2 == 0:
            z0 = z                                       # merceğin ön tepe noktası: eğilme ekseni
        # yüzeyin tepe noktası ve ekseni (küçük açı yaklaşıklığı)
        eksen = np.array([ey, -ex, 1.0])
        eksen /= np.linalg.norm(eksen)
        tepe = np.array([dx, dy, z0]) + (z - z0) * eksen
        if c == 0:
            s = ((tepe - x) @ eksen) / (u @ eksen)
            x = x + s[:, None] * u
            N = np.tile(eksen, (len(x), 1))
        else:
            M = tepe + eksen / c
            v = x - M
            b, q = np.einsum("ij,ij->i", v, u), np.einsum("ij,ij->i", v, v) - 1 / c ** 2
            s = -b - np.sign(c) * np.sqrt(np.maximum(b * b - q, 0))
            x = x + s[:, None] * u
            N = -(x - M) * c
        n2 = indis(cam, lam) + (dn + dnm if cam != "hava" else 0)
        m, ci = n1 / n2, np.einsum("ij,ij->i", u, N)
        u = m * u + (np.sqrt(np.maximum(1 - m * m * (1 - ci * ci), 0)) - m * ci)[:, None] * N
        n1, z = n2, z + t
        noktalar.append(x)
    x = x + ((z - x[:, 2]) / u[:, 2])[:, None] * u
    noktalar.append(x)
    return (x, u, noktalar) if yol else (x, u)


def toplanan(x, kayma=(0.0, 0.0)):
    """Dedektörün üstüne düşen pay."""
    return ((abs(x[:, 0] - kayma[0]) < DEDEKTOR / 2) & (abs(x[:, 1] - kayma[1]) < DEDEKTOR / 2)).mean()


def olc(su_derece, yon=0.0, n=60_000, rng=None, **kw):
    """Dönen: (dedektördeki pay, leke RMS [mikrometre], ortalama yükseklik [mm])."""
    rng = rng or np.random.default_rng(1)
    X = np.vstack([izle(*demet(su_derece, yon, n, rng), lam, **kw)[0] for lam in LAMBDALAR])
    o = X[:, :2].mean(0)
    return toplanan(X), 1e3 * math.sqrt(((X[:, :2] - o) ** 2).sum(1).mean()), math.hypot(*o)


def odak_uzakligi(lam=0.525):
    _, u = izle(np.array([[1e-3, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]), lam)
    return -1e-3 / u[0, 0] * u[0, 2]


def isit(dT):
    """20 °C'den dT kadar farklı sıcaklıkta mercek dizisi."""
    y = []
    for c, t, cam, a in YUZEYLER:
        y.append([c, t * (1 + GENLESME[cam] * dT), cam, a])
    for k in range(ILK_MERCEK, len(y)):                  # yarıçaplar da camla birlikte uzar
        y[k][0] = y[k][0] / (1 + GENLESME["N-LASF44"] * dT)
    return y


# ---------------------------------------------------------------------------
# 3. TOLERANS: 1000 sanal alıcı, her biri 12 derecede 8 yönden denenir
# ---------------------------------------------------------------------------
def tolerans_mc(sinif, ortala=False, adet=1000, n=1500, tohum=2026):
    """ortala=True: dedektör, montajda dik gelen ışığın lekesine göre ortalanır."""
    T, rng = TOLERANS[sinif], np.random.default_rng(tohum)
    r = lambda a: rng.uniform(-a, a)
    sonuc = np.zeros(adet)
    yonler = np.arange(0, 360, 45)
    for i in range(adet):
        y = [list(s) for s in YUZEYLER]
        for k in range(ILK_MERCEK, len(y)):
            y[k][0] *= 1 + r(T["R"])
            y[k][1] += r(T["t"] if y[k][2] != "hava" else T["odak"] if k == len(y) - 1 else T["aralik"])
        hata = {j: (r(T["kayma"]), r(T["kayma"]), math.radians(r(T["egim"])), math.radians(r(T["egim"])), r(T["n"]))
                for j in range(4)}
        d = np.array([r(T["ded"]), r(T["ded"])])
        if ortala:                                       # kalan ortalama hatası +/- 0,02 mm
            orta = izle(*demet(0.0, 0.0, 400, rng), 0.525, y, hata)[0][:, :2].mean(0)
            d = orta + [r(0.02), r(0.02)]
        sonuc[i] = min(toplanan(izle(*demet(12.0, f, n, rng), LAMBDALAR[j % 3], y, hata)[0], d)
                       for j, f in enumerate(yonler))
    return sonuc


# ---------------------------------------------------------------------------
# 4. GRAFİKLER
# ---------------------------------------------------------------------------
YESIL, TURUNCU, GRI = "#007A5E", "#A6530A", "#6B6B6B"


def grafik_kesit():
    fig, ax = plt.subplots(figsize=(8.2, 4.2), layout="constrained")
    z = -sum(s[1] for s in YUZEYLER[:4])
    tepe = []
    for s in YUZEYLER:
        tepe.append(z)
        z += s[1]
    son = z
    for k, (c, t, cam, a) in enumerate(YUZEYLER):
        if cam == "hava":
            continue
        a = max(a, YUZEYLER[k + 1][3])
        y = np.linspace(-a, a, 200)
        def sag(c, y, ac):                               # açıklığın dışında kenar düz
            q = np.minimum(abs(y), ac)
            return (1 - np.sqrt(np.maximum(1 - (c * q) ** 2, 0))) / c if c else 0 * y
        a1, (c2, _, _, a2) = YUZEYLER[k][3], YUZEYLER[k + 1]
        renk = "#CFE3F2" if cam == "N-LASF44" else "#E6E6E6"
        ax.fill(np.r_[tepe[k] + sag(c, y, a1), (tepe[k + 1] + sag(c2, y, a2))[::-1]], np.r_[y, y[::-1]], color=renk, ec="black", lw=0.9)
    for aci, renk, ls in [(0.0, YESIL, "-"), (12.0, TURUNCU, "--")]:
        h = np.linspace(-12.3, 12.3, 9)
        a = math.radians(dik_aci(aci))
        u = np.tile([math.sin(a), 0.0, math.cos(a)], (9, 1))
        _, _, yol = izle(np.column_stack([h, 0 * h, 0 * h]), u, 0.525, yol=True)
        yol = np.array(yol)
        geri = yol[0] - u * (19 / u[:, 2:3])             # çizim için duraktan geriye düz uzatıldı
        for i in range(9):
            ax.plot(np.r_[geri[i, 2], yol[:, i, 2]], np.r_[geri[i, 0], yol[:, i, 0]], ls, color=renk, lw=0.7)
    ax.plot([son, son], [-5, 5], color="black", lw=4, solid_capstyle="butt")
    for x, m in [(-12, "Basınç camı"), (-2.5, "Filtre"), (28, "Dört N-LASF44 mercek"), (son + 1, "APD\n10x10 mm")]:
        ax.text(x, 18.6 if x < son else 7, m, ha="center" if x < son else "left", fontsize=8)
    ax.set(xlabel="Duraktan uzaklık (mm)", ylabel="Yükseklik (mm)", aspect="equal", xlim=(-21, son + 12), ylim=(-19, 21),
           title="Alıcı: düz çizgi karşıdan, kesikli çizgi suda 12°'den gelen ışık")
    return fig


def grafik_aci(tablo):
    fig, ax = plt.subplots(figsize=(7.2, 3.5), layout="constrained")
    a = [s[0] for s in tablo]
    ax.plot(a, [100 * s[1] for s in tablo], "o-", color=YESIL, lw=2)
    ax.axhline(95, color="black", lw=1)
    ax.axvline(12, color=GRI, lw=1, ls=":")
    ax.text(0.2, 91.5, "istenen: en az %95", fontsize=8)
    ax.text(11.9, 20, "görüş açısı sınırı 12°", fontsize=8, ha="right", color="#555555")
    ax.set(xlabel="Işığın sudaki açısı (°)", ylabel="Dedektöre düşen ışık (%)", ylim=(0, 104),
           title="Mercek 12°'ye kadar ışığın tamamını dedektöre topluyor")
    return fig


def grafik_tolerans(M):
    fig, ax = plt.subplots(figsize=(7.2, 3.5), layout="constrained")
    for (ad, v), renk, ls in zip(M.items(), (TURUNCU, GRI, YESIL), ("-", "--", "-")):
        v = np.sort(100 * v)
        ax.plot(v, 100 * (1 - np.arange(len(v)) / len(v)), ls, color=renk, lw=2, label=ad)
    ax.axvline(95, color="black", lw=1)
    ax.text(94.8, 5, "istenen %95", ha="right", fontsize=8)
    ax.set(xlabel="12°'de en kötü yönden gelen ışığın dedektöre düşen bölümü (%)", ylabel="Bu değeri aşan alıcılar (%)",
           xlim=(70, 100.5), ylim=(0, 104), title="Ticari toleranslar yetmiyor, hassas toleranslar yetiyor")
    ax.legend(loc="lower left")
    return fig


# ---------------------------------------------------------------------------
# 5. ANA BÖLÜM
# ---------------------------------------------------------------------------
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    klasor = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sonuclar_C3")
    os.makedirs(klasor, exist_ok=True)
    cizgi, t0 = "-" * 78, time.time()

    f = odak_uzakligi()
    print("1) TASARIM (20 °C)")
    print(f"   Odak uzaklığı {f:.3f} mm (Zemax: 17,444) | açıklık 25 mm | F/{f / 25:.2f}")
    tablo = [(a, *olc(a)) for a in (0, 2, 4, 6, 8, 9, 10, 11, 12, 12.5, 13, 13.5, 14)]
    print(f"   {'Su açısı':>9}{'Dedektöre düşen':>17}{'Leke RMS':>11}{'Lekenin yeri':>14}")
    for a, p, rms, h in tablo:
        print(f"   {a:>8.1f}°{100 * p:>16.1f}%{rms:>8.0f} µm{h:>11.2f} mm")
    with open(os.path.join(klasor, "C3_toplama.csv"), "w", newline="", encoding="utf-8-sig") as d:
        y = csv.writer(d, delimiter=";")
        y.writerow(["Su_acisi_derece", "Dedektore_dusen_yuzde", "Leke_RMS_um", "Lekenin_yeri_mm"])
        y.writerows([[f"{v:.2f}".replace(".", ",") for v in (a, 100 * p, rms, h)] for a, p, rms, h in tablo])

    print(cizgi + "\n2) SICAKLIK (yeniden odaklama yok)")
    for T in (0, 20, 40):
        p, rms, h = olc(12.0, yuzeyler=isit(T - 20), dn=DNDT * (T - 20))
        print(f"   {T:>3} °C: 12°'de dedektöre düşen %{100 * p:.1f} | leke {rms:.0f} µm | lekenin yeri {h:.3f} mm")

    print(cizgi + "\n3) TOLERANS: 1000 sanal alıcı (12°'de en kötü yön)")
    M = {"Ticari toleranslar": tolerans_mc("Ticari"), "Hassas toleranslar": tolerans_mc("Hassas"),
         "Hassas + dedektör ışıkla ortalanmış": tolerans_mc("Hassas", ortala=True)}
    for ad, v in M.items():
        print(f"   {ad:<37} %95'i sağlayan: %{100 * (v >= HEDEF).mean():5.1f} | ortanca %{100 * np.median(v):.1f} | en kötü %5 sınırı %{100 * np.percentile(v, 5):.1f}")

    for ad, fig in [("C10_Alici_Kesit", grafik_kesit()), ("C11_Alici_Toplama", grafik_aci(tablo)), ("C12_Alici_Tolerans", grafik_tolerans(M))]:
        fig.savefig(os.path.join(klasor, ad + ".png"), dpi=150)
        plt.close(fig)
    print("=" * 78 + f"\nSüre {time.time() - t0:.0f} s. Sonuçlar: {klasor}")


if __name__ == "__main__":
    main()
