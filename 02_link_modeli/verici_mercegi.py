# -*- coding: utf-8 -*-
"""
PROJE C - Su altı optik haberleşme: verici merceği (4. Gün)
===========================================================
LED ışığı her yöne saçılır. Görev onu suda 10 dereceye kadar olan koniye toplamak.
Verici: 4 yeşil LED (OSRAM GT CSSPM1.13), her birinin önünde AYNI mercek:
düz-dışbükey, N-LASF44, R = 6,5 mm, kalınlık 6,0 mm, çap 12 mm, düz yüzü LED'e bakar.

Bu dosya ışınları tek tek mercekten geçirir ve çıkan hüzmeyi ölçer. Zemax'taki
Non-Sequential hesabın aynısını yapar; iki sonucu karşılaştırmak için yazıldı.

Ölçü: ŞİDDET [W/sr], yani bir yöndeki birim katı açıya giden güç. Uzaktaki alıcının
gördüğü ışık yalnızca buna bağlıdır. Bütün şiddetler LED'in saçtığı 1 W içindir.

Çalıştırma: python verici_mercegi.py     Çıktılar: sonuclar_C4/ klasörü
Aynı klasörde su_alti_optik_link.py bulunmalı.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su_alti_optik_link as g1

# ---------------------------------------------------------------------------
# 1. GİRDİLER   [K] kaynaktan   [V] varsayım   [T] tasarım seçimi     uzunluklar mm
# ---------------------------------------------------------------------------
KAYNAK = 1.45           # [V] LED'in görünen kenarı: 1 mm çip x silikon kubbenin 1,45 büyütmesi
ARALIK = 1.7            # [T] çip düzleminden merceğin düz yüzüne
R_MERCEK = 6.5          # [T] dışbükey yüzün eğrilik yarıçapı
KALINLIK = 6.0          # [T] merkez kalınlığı
YARI_ON, YARI_ARKA = 6.0, 5.5   # [T] düz yüzün ve dışbükey yüzün açık yarıçapı
N_SU = g1.N_SU
KAPLAMA = 0.96          # [V] merceğin 2, pencerenin 2 yüzeyi (yansıma önleyici kaplamalı)
LED_DONME = np.radians([0, 45, 0, 45])   # [T] çip kare; iki LED'i çevirmek hüzmeyi yuvarlaklaştırır
GEREKEN = 3.11          # C-SYS-036: 1. Gün bütçesinin 10 derecede istediği şiddet [W/sr/W]

# Tolerans sınıfları: her değer +/- sınır, düzgün dağılım. "Seçilen": ucuz mercek + özenli montaj
TOLERANS = {
    "Ticari": dict(led=0.20, mercek=0.10, aralik=0.20, R=0.065, t=0.20, egim=1.0, n=0.0010, guc=0.10),
    "Seçilen": dict(led=0.10, mercek=0.05, aralik=0.10, R=0.065, t=0.20, egim=1.0, n=0.0010, guc=0.10),
    "Hassas": dict(led=0.10, mercek=0.05, aralik=0.10, R=0.030, t=0.10, egim=0.5, n=0.0005, guc=0.10),
}
KAYNAK_ARALIGI = (1.3, 1.6)     # [V] görünen kenar tam bilinmiyor; her üretimde rastgele


def n_lasf44(lam_nm=g1.LAMBDA):
    """[K] SCHOTT kataloğu, Sellmeier formülü."""
    L = (lam_nm * 1e-3) ** 2
    B, C = (1.78897105, 0.38675867, 1.30506243), (0.00872506277, 0.0308085023, 92.7743824)
    return math.sqrt(1 + sum(b * L / (L - c) for b, c in zip(B, C)))


# ---------------------------------------------------------------------------
# 2. IŞIN İZLEME
# ---------------------------------------------------------------------------
def kaynaktan_cik(rng, n, kenar=KAYNAK):
    """Kare yüzeyden Lambert ışıma: şiddet cos(teta) ile azalır -> sin(teta) = kök(rastgele)."""
    x = np.column_stack([rng.uniform(-kenar / 2, kenar / 2, (n, 2)), np.zeros(n)])
    s, f = np.sqrt(rng.random(n)), 2 * math.pi * rng.random(n)
    return x, np.column_stack([s * np.cos(f), s * np.sin(f), np.sqrt(1 - s ** 2)])


def kir(u, N, n1, n2):
    """Vektörel Snell yasası. N: yüzey dikmesi (ışınla aynı yöne bakar)."""
    m, c = n1 / n2, np.einsum("ij,ij->i", u, N)
    d = 1 - m ** 2 * (1 - c ** 2)                       # negatifse tam yansıma
    return m * u + (np.sqrt(np.maximum(d, 0)) - m * c)[:, None] * N, d > 0


def egdir(v, a):
    """x ekseni çevresinde a [derece] döndürür."""
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.column_stack([v[:, 0], c * v[:, 1] - s * v[:, 2], s * v[:, 1] + c * v[:, 2]])


def dondur_z(v, f):
    """Optik eksen çevresinde f [radyan] döndürür."""
    c, s = math.cos(f), math.sin(f)
    return np.column_stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]])


def mercekten_gecir(x, u, n=None, R=R_MERCEK, t=KALINLIK, g=ARALIK, kayma=(0.0, 0.0), egim=0.0):
    """Dönen: çıkan ışınların yeri ve yönü (mercek açıklığını kaçıranlar düşer)."""
    n = n_lasf44() if n is None else n
    x = x + np.array([kayma[0], kayma[1], -g])          # başlangıç: düz yüzün ortası
    x, u = egdir(x, egim), egdir(u, egim)
    x = x - (x[:, 2] / u[:, 2])[:, None] * u            # 1) düz yüz
    k = np.hypot(x[:, 0], x[:, 1]) <= YARI_ON
    x, (u, _) = x[k], kir(u[k], np.tile([0.0, 0.0, 1.0], (k.sum(), 1)), 1.0, n)
    v = x - np.array([0, 0, t - R])                     # 2) küre: merkezi z = t - R'de
    b = np.einsum("ij,ij->i", v, u)
    d = b ** 2 - np.einsum("ij,ij->i", v, v) + R ** 2
    k = d > 0
    x, u, v, b, d = x[k], u[k], v[k], b[k], d[k]
    s = -b + np.sqrt(d)
    x, N = x + s[:, None] * u, (v + s[:, None] * u) / R
    k = (np.hypot(x[:, 0], x[:, 1]) <= YARI_ARKA) & (N[:, 2] > 0)
    u, k2 = kir(u[k], N[k], n, 1.0)
    return egdir(x[k][k2], -egim), egdir(u[k2], -egim)


def suda_aci(u):
    """Düz pencereden suya geçiş: sin(teta) 1,34'e bölünür (Snell). [derece]"""
    return np.degrees(np.arcsin(np.hypot(u[:, 0], u[:, 1]) / N_SU))


def halka_kati_aci(a1, a2):
    return 2 * math.pi * (math.cos(math.radians(a1)) - math.cos(math.radians(a2)))


def profil(u, n, adim=0.5, son=15.0):
    """Su açısına göre şiddet [W/sr/W]."""
    k = np.arange(0, son + adim / 2, adim)
    say = np.histogram(suda_aci(u), k)[0]
    return 0.5 * (k[:-1] + k[1:]), say / n / np.array([halka_kati_aci(a, b) for a, b in zip(k[:-1], k[1:])])


def kenar_sektor(u, n, sektor=8):
    """10 derece çevresindeki (9,5-10,5) halkanın 8 yöndeki şiddeti (yönler: kenarlar ve köşegenler)."""
    a = suda_aci(u)
    k = (a > 9.5) & (a < 10.5)
    f = (np.arctan2(u[k, 1], u[k, 0]) + math.pi / sektor) % (2 * math.pi)
    return np.histogram(f, sektor, (0, 2 * math.pi))[0] / n / (halka_kati_aci(9.5, 10.5) / sektor)


def dene(rng, adet=1_000_000, kenar=KAYNAK, **kw):
    """Dönen: (10 derecede ortalama, en kötü yön, merkez, mercekten çıkan pay)."""
    _, u = mercekten_gecir(*kaynaktan_cik(rng, adet, kenar), **kw)
    s = kenar_sektor(u, adet)
    return s.mean(), s.min(), (suda_aci(u) < 2).sum() / adet / halka_kati_aci(0, 2), len(u) / adet


# ---------------------------------------------------------------------------
# 3. TOLERANS: 1000 sanal verici, her birinde 4 LED ve 4 mercek
# ---------------------------------------------------------------------------
def tolerans_mc(sinif, adet=1000, n=40_000, tohum=2026):
    T, rng = TOLERANS[sinif], np.random.default_rng(tohum)
    r = lambda a: rng.uniform(-a, a)
    sonuc = np.zeros((adet, 4, 8))
    for i in range(adet):
        kenar = rng.uniform(*KAYNAK_ARALIGI)
        for j in range(4):
            x, u = kaynaktan_cik(rng, n, kenar)
            f = rng.uniform(0, 2 * math.pi)             # merceğin eğilme yönü rastgele
            x = dondur_z(x, LED_DONME[j] - f)           # LED kartta 0 veya 45 derece dönük
            _, u = mercekten_gecir(x, u, n=n_lasf44() + r(T["n"]), R=R_MERCEK + r(T["R"]), t=KALINLIK + r(T["t"]),
                                   g=ARALIK + r(T["aralik"]), egim=r(T["egim"]),
                                   kayma=(r(T["led"]) + r(T["mercek"]), r(T["led"]) + r(T["mercek"])))
            sonuc[i, j] = (1 + r(T["guc"])) * kenar_sektor(dondur_z(u, f), n)
    return sonuc


# ---------------------------------------------------------------------------
# 4. GRAFİKLER
# ---------------------------------------------------------------------------
YESIL, TURUNCU, GRI = "#007A5E", "#A6530A", "#6B6B6B"


def grafik_kesit():
    fig, ax = plt.subplots(figsize=(7.2, 3.3), layout="constrained")
    y = np.linspace(-YARI_ARKA, YARI_ARKA, 200)
    kure = ARALIK + KALINLIK - R_MERCEK + np.sqrt(R_MERCEK ** 2 - y ** 2)
    ax.fill(np.r_[ARALIK, kure[0], kure, kure[-1], ARALIK], np.r_[-6, -6, y, 6, 6], color="#CFE3F2", ec="black", lw=1)
    for x0, r in [(0.0, YESIL), (KAYNAK / 2, TURUNCU)]:
        a = np.radians(np.linspace(-66, 66, 23))
        x = np.tile([x0, 0.0, 0.0], (len(a), 1))
        u = np.column_stack([np.sin(a), 0 * a, np.cos(a)])
        for i in range(len(a)):
            x2, u2 = mercekten_gecir(x[i:i + 1], u[i:i + 1])
            if not len(x2):
                continue
            q = x[i] + (ARALIK / u[i, 2]) * u[i]
            x2 = x2[0] + [0, 0, ARALIK]
            uc = x2 + (22 - x2[2]) / u2[0, 2] * u2[0]
            ax.plot([x[i, 2], q[2], x2[2], uc[2]], [x[i, 0], q[0], x2[0], uc[0]], color=r, lw=0.7,
                    ls="-" if x0 == 0 else "--")
    ax.plot([0, 0], [-KAYNAK / 2, KAYNAK / 2], color="black", lw=4, solid_capstyle="butt")
    ax.annotate("LED", (0, -0.8), xytext=(-1.4, -4.6), arrowprops=dict(arrowstyle="-", lw=0.7), ha="center")
    ax.text(3.0, -7.4, "N-LASF44", ha="center")
    ax.text(-2.1, 9.6, "Düz çizgi: çipin ortası\nKesikli çizgi: çipin kenarı", fontsize=8, va="top")
    ax.set(xlabel="LED'den uzaklık (mm)", ylabel="Yükseklik (mm)", xlim=(-2.5, 22), ylim=(-10, 10), aspect="equal",
           title="Tek mercek, LED ışığını dar bir koniye topluyor")
    return fig


def grafik_huzme(a, I):
    fig, ax = plt.subplots(figsize=(7.2, 3.5), layout="constrained")
    m = g1.lambert_m(g1.HUZME_DER)
    x = np.linspace(0, 15, 200)
    ax.plot(x, 0.8 * (m + 1) / (2 * math.pi) * np.cos(np.radians(x)) ** m, "--", color=GRI, lw=1.6)
    ax.plot(a, KAPLAMA * I, color=YESIL, lw=2.2)
    ax.text(2.6, 8.6, "1. Gün varsayımı (Lambert, %80 verim)", color="#555555")
    ax.text(0.3, 5.0, "Gerçek mercek", color=YESIL)
    ax.plot([0, 10], [GEREKEN] * 2, color="black", lw=1)
    ax.plot([10, 10], [0, GEREKEN], color="black", lw=1)
    ax.text(0.3, GEREKEN - 0.75, "İstenen: 10°'ye kadar en az 3,11 W/sr", fontsize=8)
    ax.set(xlabel="Sudaki açı (°)", ylabel="Şiddet (W/sr, LED'in 1 W'ı için)", xlim=(0, 15), ylim=(0, 10),
           title="Mercek ışığı ortadan alıp gereken yere, kenara taşıyor")
    return fig


def grafik_tolerans(M):
    fig, ax = plt.subplots(figsize=(7.2, 3.3), layout="constrained")
    for ad, r, ls in [("Ticari", TURUNCU, "-"), ("Seçilen", YESIL, "--")]:
        m = M[ad]
        v = np.sort(KAPLAMA * m.mean(1).min(1))
        ax.plot(v, 100 * (1 - np.arange(len(v)) / len(v)), ls, color=r, lw=2, label=f"{ad} toleranslar, 4 LED birlikte")
    v = np.sort(KAPLAMA * M["Seçilen"].reshape(-1, 8).min(1))
    ax.plot(v, 100 * (1 - np.arange(len(v)) / len(v)), ":", color=GRI, lw=2, label="Seçilen toleranslar, LED tek başına")
    ax.axvline(GEREKEN, color="black", lw=1)
    ax.text(GEREKEN - 0.04, 8, "istenen\n3,11", ha="right", fontsize=8)
    ax.set(xlabel="10°'de en kötü yöndeki şiddet (W/sr, LED'in 1 W'ı için)", ylabel="Bu değeri aşan pay (%)", xlim=(1.5, 5.2), ylim=(0, 104),
           title="Dört LED'in hataları birbirini örtüyor")
    ax.legend(loc="lower left")
    return fig


# ---------------------------------------------------------------------------
# 5. ANA BÖLÜM
# ---------------------------------------------------------------------------
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    klasor = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sonuclar_C4")
    os.makedirs(klasor, exist_ok=True)
    cizgi, t0, rng = "-" * 78, time.time(), np.random.default_rng(1)

    n = 6_000_000
    parca = [mercekten_gecir(*kaynaktan_cik(rng, n // 6))[1] for _ in range(6)]
    u = np.vstack(parca)
    a, I = profil(u, n)
    print("1) TASARIM (LED'in saçtığı 1 W için, kaplama kaybı hariç)")
    print(f"   N-LASF44 indisi {n_lasf44():.4f} | mercekten çıkan pay %{100 * len(u) / n:.1f} | suda 10° içine düşen %{100 * (suda_aci(u) < 10).mean() * len(u) / n:.1f}")
    print(f"   Şiddet: merkez {(suda_aci(u) < 2).sum() / n / halka_kati_aci(0, 2):.2f}, tepe {I.max():.2f} ({a[I.argmax()]:.0f}°), 10°'de {kenar_sektor(u, n).mean():.2f} W/sr")
    print(f"   Kaplamayla 10°'de {KAPLAMA * kenar_sektor(u, n).mean():.2f}, istenen {GEREKEN} -> {10 * math.log10(KAPLAMA * kenar_sektor(u, n).mean() / GEREKEN):+.1f} dB")
    print("   su_alti_optik_link.py içindeki HUZME_TABLO ile en büyük fark: %"
          f"{100 * max(abs(np.interp(x, a, I) / y - 1) for x, y in g1.HUZME_TABLO if y > 1):.1f}")
    with open(os.path.join(klasor, "C4_huzme_profili.csv"), "w", newline="", encoding="utf-8-sig") as f:
        y = csv.writer(f, delimiter=";")
        y.writerow(["Su_acisi_derece", "Siddet_W_sr_W"])
        y.writerows([[f"{p:.2f}".replace(".", ","), f"{q:.3f}".replace(".", ",")] for p, q in zip(a, I)])

    s0 = kenar_sektor(u, n)
    print(f"   Yöne göre 10° şiddeti: tek LED'de {s0.min():.2f} ... {s0.max():.2f} (çip kare); iki LED 45° dönükse {(s0 + np.roll(s0, 1)).min() / 2:.2f} ... {(s0 + np.roll(s0, 1)).max() / 2:.2f}")
    print(cizgi + "\n2) DUYARLILIK: tek şey değişirse 10°'deki şiddet")
    print(f"   {'':<34}{'ortalama':>10}{'en kötü yön':>13}{'merkez':>9}{'çıkan pay':>11}")
    for ad, kw in [("Tasarım değeri", {}), ("LED 0,1 mm yana", dict(kayma=(0.1, 0))), ("LED 0,2 mm yana", dict(kayma=(0.2, 0))),
                   ("LED 0,3 mm yana", dict(kayma=(0.3, 0))),
                   ("Aralık 1,5 mm", dict(g=1.5)), ("Aralık 1,9 mm", dict(g=1.9)), ("Aralık 2,2 mm", dict(g=2.2)),
                   ("Yarıçap 6,4 mm", dict(R=6.4)), ("Yarıçap 6,6 mm", dict(R=6.6)), ("Kalınlık 5,8 mm", dict(t=5.8)),
                   ("Kalınlık 6,2 mm", dict(t=6.2)), ("Mercek 1° eğik", dict(egim=1.0)), ("LED görünen kenarı 1,2 mm", dict(kenar=1.2)),
                   ("LED görünen kenarı 1,7 mm", dict(kenar=1.7)), ("510 nm", dict(n=n_lasf44(510))), ("540 nm", dict(n=n_lasf44(540)))]:
        o, k, m, e = dene(np.random.default_rng(3), **kw)
        print(f"   {ad:<34}{o:>10.2f}{k:>13.2f}{m:>9.2f}{100 * e:>10.1f}%")

    print(cizgi + "\n3) TOLERANS: 1000 sanal verici (10°'de en kötü yön, kaplama dahil)")
    M = {ad: tolerans_mc(ad) for ad in TOLERANS}
    for ad, m in M.items():
        d, t, uc = KAPLAMA * m.mean(1).min(1), KAPLAMA * m.reshape(-1, 8).min(1), KAPLAMA * (m[:, :3].sum(1) / 4).min(1)
        print(f"   {ad:<8} 4 LED birlikte: ortanca {np.median(d):.2f}, en kötü %5 sınırı {np.percentile(d, 5):.2f}, isteneni sağlayan %{100 * (d >= GEREKEN).mean():.1f}"
              f" | tek LED: %{100 * (t >= GEREKEN).mean():.0f} | 1 LED sönerse ortanca {np.median(uc):.2f}")
    print(f"   Link bütçesine giren MONTAJ_T: {np.percentile(M['Seçilen'].mean(1).min(1), 5) / g1.HUZME_TABLO[19][1]:.2f}  ({g1.HUZME_TABLO[19][0]}° şiddetine göre)")
    np.savez_compressed(os.path.join(klasor, "tolerans.npz"), **M)

    print(cizgi + "\n4) LED: güç ve ısı")
    P1 = 2 * g1.P_ORT / (1 + g1.SONME) / 4
    I_ma = P1 / 0.254 * 350
    isi = 0.5 * 0.93 * I_ma / 350 - g1.P_ORT / 4
    print(f"   '1' bitinde LED başına {1e3 * P1:.0f} mW optik -> yaklaşık {I_ma:.0f} mA (veri sayfası: 350 mA'de 254 mW, en çok 1000 mA)")
    print(f"   LED başına ortalama ısı {isi:.2f} W -> çip, lehim noktasından {isi * 6.4:.1f} °C sıcak (6,4 K/W)")
    print(f"   4 LED'in ortalama elektrik gücü {4 * 0.5 * 0.93 * I_ma / 350:.1f} W (sürücü hariç)")

    for ad, fig in [("C13_Verici_Kesit", grafik_kesit()), ("C14_Huzme", grafik_huzme(a, I)), ("C15_Verici_Tolerans", grafik_tolerans(M))]:
        fig.savefig(os.path.join(klasor, ad + ".png"))
        plt.close(fig)
    print("=" * 78 + f"\nSüre {time.time() - t0:.0f} s. Sonuçlar: {klasor}")


if __name__ == "__main__":
    main()
