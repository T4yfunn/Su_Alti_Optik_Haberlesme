# -*- coding: utf-8 -*-
"""
PROJE C - Su altı optik haberleşme: Monte Carlo ile saçılma (2. Gün, 4. Gün'de gerçek hüzmeyle güncellendi)
====================================================================
1. Gün'de saçılan ışığı iki sınırla kuşattık:
  KÖTÜMSER : saçılan her foton kayıp          İYİMSER : hiçbiri kayıp değil
Bugün fotonları suda tek tek izleyip gerçekte kaçının alıcıya girdiğini sayıyoruz.

Bir fotonun yolculuğu:
  LED'den çık -> rastgele bir yol git -> saçıl (yeni yön) -> yine git -> ...
  -> alıcının uzaklığından geçerken doğru yerde ve doğru açıda mı? -> say

Üç hesap hilesi (hepsi sonucu değiştirmeden gürültüyü azaltır):
  1) Soğurmada fotonu öldürmek yerine AĞIRLIĞINI e^(-a x yol) ile azaltırız.
  2) Hiç saçılmayan ışığı saymayız; onun kesin formülü 1. Gün'de var.
  3) 25 mm'lik mercek yerine, hüzme eksenine aynı açıdaki HALKAYI sayarız.
     Hüzme ekseni çevresinde her yer eşdeğerdir; halka binlerce kat büyüktür.

Çalıştırma: python monte_carlo_sacilma.py     Çıktılar: sonuclar_C2/ klasörü
Aynı klasörde su_alti_optik_link.py (1. Gün) bulunmalı.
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
import su_alti_optik_link as g1        # 1. Gün: bütün girdiler ve link bütçesi

# ---------------------------------------------------------------------------
# 1. AYARLAR
# ---------------------------------------------------------------------------
N_FOTON = 400_000          # su tipi başına foton
N_GRUP = 20                # istatistik hatası için grup sayısı
TOHUM = 2026               # aynı tohum = aynı rastgele sayılar = aynı sonuç
HALKA_DER = 1.0            # halkanın yarı genişliği [derece]
C0, N_GRUP_INDIS = 0.299792458, 1.36   # ışık hızı [m/ns]; [V] sudaki grup kırılma indisi

# [K] Fournier-Forand saçılma fonksiyonu. n ve mu, Petzold'un ortalama parçacığının
# geri saçılma oranını (0,0183) verecek biçimde seçildi.
FF_N, FF_MU = 1.10, 3.5835
HG_G = 0.9185              # [K] aynı oranı veren Henyey-Greenstein (karşılaştırma için)

MENZILLER = {"Berrak okyanus": [5, 10, 15, 20, 25, 30, 35],
             "Kıyı suyu": [2, 4, 6, 8, 10, 12, 15, 18, 22],
             "Bulanık liman": [1, 2, 3, 4, 5, 6, 8, 10]}
FOVLAR = [10.0, 12.0, 15.0, 20.0, 25.0, 30.0]         # denenecek yarı görüş açıları [derece]
ALFALAR = np.radians(np.arange(0, 360, 45))           # alıcının eğildiği yön (8 seçenek)


# ---------------------------------------------------------------------------
# 2. SAÇILMA AÇISI
# ---------------------------------------------------------------------------
def ff_kumulatif(psi, n=FF_N, mu=FF_MU):
    """Işığın psi açısından küçük açılara saçılan bölümü (0..1)."""
    nu = (3 - mu) / 2
    d = lambda x: 4 / (3 * (n - 1) ** 2) * np.sin(x / 2) ** 2
    dp, d180 = d(psi), d(math.pi)
    return ((1 - dp ** (nu + 1)) - (1 - dp ** nu) * np.sin(psi / 2) ** 2) / ((1 - dp) * dp ** nu) \
        + (1 - d180 ** nu) / (8 * (d180 - 1) * d180 ** nu) * np.cos(psi) * np.sin(psi) ** 2


PSI = np.logspace(-7, math.log10(math.pi), 6000)
KUM = np.maximum.accumulate(np.nan_to_num(ff_kumulatif(PSI)))
KUM = (KUM - KUM[0]) / (KUM[-1] - KUM[0])


def sacilma_acisi(rng, n, tur="FF"):
    """Rastgele saçılma açısı: ters kümülatif yöntem."""
    u = rng.random(n)
    if tur == "FF":
        return np.interp(u, KUM, PSI)
    s = (1 - HG_G ** 2) / (1 - HG_G + 2 * HG_G * u)
    return np.arccos(np.clip((1 + HG_G ** 2 - s ** 2) / (2 * HG_G), -1, 1))


def dondur(u, psi, fi):
    """u yönlerini psi kadar, fi çevresinde döndürür (yeni yönler birim vektör)."""
    yard = np.where(np.abs(u[:, 2:3]) < 0.9, [[0., 0., 1.]], [[1., 0., 0.]])
    e1 = np.cross(yard, u)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(u, e1)
    s = np.sin(psi)
    v = np.cos(psi)[:, None] * u + (s * np.cos(fi))[:, None] * e1 + (s * np.sin(fi))[:, None] * e2
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# 3. FOTON TAKİBİ
# ---------------------------------------------------------------------------
HUZME_ACI = np.radians(np.linspace(0, g1.HUZME_TABLO[-1][0], 3001))
_i = np.interp(np.degrees(HUZME_ACI), *zip(*g1.HUZME_TABLO)) * np.sin(HUZME_ACI)
HUZME_KUM = np.r_[0, np.cumsum(0.5 * (_i[1:] + _i[:-1]))]
HUZME_KUM /= HUZME_KUM[-1]              # 0..1: ışığın bu açıya kadar olan bölümü


def kaynaktan_cik(rng, n):
    """4. Gün'de tasarlanan merceğin gerçek hüzmesi, ekseni +z (ters kümülatif yöntem)."""
    c = np.cos(np.interp(rng.random(n), HUZME_KUM, HUZME_ACI))
    s, f = np.sqrt(1 - c ** 2), 2 * math.pi * rng.random(n)
    return np.column_stack([s * np.cos(f), s * np.sin(f), c])


def foton_izle(su, n, rng, tur="FF", dogrudan_say=False):
    """
    Dönen: W[menzil, alfa, FOV] = mercek alanı 1 m2 olsaydı toplanacak güç / çıkan güç
           D = alıcıya giren saçılmış ışığın (menzil no, gecikme[ns], ağırlık) listesi
    """
    a, b = g1.SU[su]["a"], g1.SU[su]["b"]
    R = np.array(MENZILLER[su], float)
    fi0, dfi = math.radians(g1.HATA_DER), math.radians(HALKA_DER)
    halka = 2 * math.pi * R ** 2 * (math.cos(fi0 - dfi) - math.cos(fi0 + dfi))      # alan [m2]
    cos_fov = np.cos(np.radians(FOVLAR))
    psi_a = math.radians(g1.HATA_DER)                   # alıcının eğikliği
    W = np.zeros((len(R), len(ALFALAR), len(FOVLAR)))
    D = []
    x, u = np.zeros((n, 3)), kaynaktan_cik(rng, n)
    yol, mertebe = np.zeros(n), 0
    while len(x):
        s = rng.exponential(1 / b, len(x))              # bir sonraki saçılmaya kadar yol
        if mertebe > 0 or dogrudan_say:
            xu, r2 = np.einsum("ij,ij->i", x, u), np.einsum("ij,ij->i", x, x)
            for j, Rj in enumerate(R):
                disk = xu ** 2 - r2 + Rj ** 2           # Rj yarıçaplı küreden dışarı çıkış
                t = -xu + np.sqrt(np.maximum(disk, 0))
                k = np.nonzero((disk > 0) & (t > 0) & (t < s))[0]
                if not len(k):
                    continue
                er = (x[k] + t[k, None] * u[k]) / Rj
                sec = np.abs(np.arccos(np.clip(er[:, 2], -1, 1)) - fi0) < dfi       # halkada mı?
                k, er = k[sec], er[sec]
                if not len(k):
                    continue
                uk, L = u[k], yol[k] + t[k]
                w = np.exp(-a * L) / halka[j]
                rho = np.hypot(er[:, 0], er[:, 1])
                et = np.column_stack([er[:, 2] * er[:, 0] / rho, er[:, 2] * er[:, 1] / rho, -rho])
                ef = np.column_stack([-er[:, 1] / rho, er[:, 0] / rho, np.zeros(len(k))])
                cr, ct, cf = (np.einsum("ij,ij->i", uk, e) for e in (er, et, ef))
                for i, al in enumerate(ALFALAR):        # eğik mercek normali ile açı
                    cn = math.cos(psi_a) * cr + math.sin(psi_a) * (math.cos(al) * ct + math.sin(al) * cf)
                    kat = w * cn / np.maximum(cr, 1e-3)
                    for q, cf0 in enumerate(cos_fov):
                        W[j, i, q] += kat[cn >= cf0].sum()
                    if i % 2 == 0:
                        ic = cn >= cos_fov[FOVLAR.index(g1.FOV_DER)]
                        D.append(np.column_stack([np.full(ic.sum(), j), (L[ic] - Rj) * N_GRUP_INDIS / C0, kat[ic]]))
        x, yol = x + s[:, None] * u, yol + s
        kal = (np.einsum("ij,ij->i", x, x) < R[-1] ** 2) & (yol < 4 * R[-1])
        x, u, yol = x[kal], u[kal], yol[kal]
        if not len(x) or (dogrudan_say and mertebe == 0 and tur == "yok"):
            break
        u = dondur(u, sacilma_acisi(rng, len(x), tur), 2 * math.pi * rng.random(len(x)))
        mertebe += 1
    pay = g1.CIKAN_PAY * g1.MONTAJ_T                  # LED'in saçtığı ışığın suya çıkan bölümü
    return pay * W / n, (np.vstack(D) * [1, 1, pay] if D else np.zeros((0, 3)))


def dogrudan(su, R):
    """Hiç saçılmayan ışık, mercek alanı 1 m2 için (kesin formül)."""
    s = g1.SU[su]
    return g1.geo_kazanc(R) / g1.alan_m2(g1.SECILEN) * math.exp(-(s["a"] + s["b"]) * R)


def simulasyon(su, tur="FF", n=N_FOTON):
    """Gruplar hâlinde çalıştırır: ortalama, standart hata ve gecikme listesi."""
    ana = np.random.SeedSequence([TOHUM, list(g1.SU).index(su), 0 if tur == "FF" else 1])
    W, D = [], []
    for t in ana.spawn(N_GRUP):
        w, d = foton_izle(su, n // N_GRUP, np.random.default_rng(t), tur)
        W.append(w)
        D.append(d)
    W = np.array(W)
    return dict(su=su, R=np.array(MENZILLER[su], float), W=W.mean(0),
                se=W.std(0, ddof=1) / math.sqrt(N_GRUP), D=np.vstack(D))


# ---------------------------------------------------------------------------
# 4. YENİ LİNK BÜTÇESİ
# ---------------------------------------------------------------------------
I12 = FOVLAR.index(g1.FOV_DER)


def katki_dB(sim, R, nasil="en_kotu"):
    """Saçılmış ışığın kötümser bütçeye eklediği dB. en_kotu: en elverişsiz eğilme yönü."""
    w = sim["W"][:, :, I12]
    w = w.min(1) if nasil == "en_kotu" else w.mean(1)
    k = [10 * math.log10(1 + wi / dogrudan(sim["su"], Ri)) for wi, Ri in zip(w, sim["R"])]
    return float(np.interp(R, np.r_[0, sim["R"]], np.r_[0, k]))


def marj_mc(sim, R, **kw):
    return g1.marj_dB(R, sim["su"], **kw) + katki_dB(sim, R)


def menzil_mc(sim, marj=0.0, **kw):
    lo, hi = 0.5, float(sim["R"][-1])
    if marj_mc(sim, hi, **kw) > marj:
        return hi
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if marj_mc(sim, mid, **kw) >= marj else (lo, mid)
    return lo


def gecikme(sim, Ri):
    """Gecikme yayılması ve 10 Mbit/s'de bitlerin karışma cezası."""
    j = list(sim["R"]).index(Ri)
    d = sim["D"][sim["D"][:, 0] == j]
    N = N_FOTON // N_GRUP * N_GRUP * 4                  # 4 eğilme yönünün ortalaması
    tau, w = d[:, 1], d[:, 2] / N
    w0 = dogrudan(sim["su"], Ri)
    top = w.sum() + w0
    ort = (w * tau).sum() / top
    rms = math.sqrt((w * tau ** 2).sum() / top - ort ** 2)
    sira = np.argsort(tau)
    kum = (w0 + np.cumsum(w[sira])) / top
    t99 = tau[sira][np.searchsorted(kum, 0.99)]
    T = 1e9 / g1.R_BIT
    tasan = (w * np.minimum(tau / T, 1)).sum() / top    # sonraki bite taşan enerji payı
    return rms, t99, -10 * math.log10(1 - 2 * tasan), tau[sira], kum


def fov_analizi(sim, Ri):
    """Görüş açısı büyüyünce daha çok saçılmış ışık girer ama mercek küçülür (etendue)."""
    j = list(sim["R"]).index(Ri)
    P = [(dogrudan(sim["su"], Ri) + sim["W"][j, :, q].min()) * g1.alan_m2(g1.SECILEN, f) for q, f in enumerate(FOVLAR)]
    return 10 * np.log10(np.array(P) / P[I12])


def en_sig_derinlik_mc(sim, bakis, det):
    R = g1.GEREKSINIM[sim["su"]][1]
    for z in np.arange(0, 100.1, 0.5):
        Pb = g1.arka_plan_W(z, sim["su"], bakis, det)
        if marj_mc(sim, R, P_arka=Pb, det=det) >= g1.MARJ_HEDEF and g1.dc_gerilim(Pb, det) <= g1.V_DOYMA:
            return z
    return float("nan")


# ---------------------------------------------------------------------------
# 5. GRAFİKLER
# ---------------------------------------------------------------------------
def grafik_yollar():
    rng = np.random.default_rng(4)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.0), layout="constrained")
    for eks, (su, r) in zip(ax, g1.RENK.items()):
        Ri = g1.GEREKSINIM[su][1]
        n = 60
        x, u = np.zeros((n, 3)), kaynaktan_cik(rng, n)
        yollar = [[p] for p in x.copy()]
        canli = np.arange(n)
        for _ in range(60):
            s = rng.exponential(1 / g1.SU[su]["b"], len(canli))
            x[canli] += s[:, None] * u[canli]
            for i in canli:
                yollar[i].append(x[i].copy())
            canli = canli[np.linalg.norm(x[canli], axis=1) < 1.3 * Ri]
            if not len(canli):
                break
            u[canli] = dondur(u[canli], sacilma_acisi(rng, len(canli)), 2 * math.pi * rng.random(len(canli)))
        for y in yollar:
            y = np.array(y)
            eks.plot(y[:, 0], y[:, 2], color=r, lw=0.6, alpha=0.6)
        eks.plot([-0.12 * Ri, 0.12 * Ri], [Ri, Ri], color="black", lw=2)
        eks.set(xlim=(-0.6 * Ri, 0.6 * Ri), ylim=(0, 1.1 * Ri), title=f"{su}, {Ri:.0f} m", xlabel="Yana kayma (m)")
        eks.set_aspect("equal")
    ax[0].set_ylabel("İstasyondan yükseklik (m)")
    return fig


def grafik_marj(sims):
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.3), layout="constrained", sharey=True)
    for eks, sim in zip(ax, sims):
        su, r = sim["su"], g1.RENK[sim["su"]]
        R = np.linspace(sim["R"][0], sim["R"][-1], 150)
        eks.plot(R, [g1.marj_dB(x, su, "iyimser") for x in R], ":", color="#6B6B6B", label="iyimser sınır")
        eks.plot(R, [marj_mc(sim, x) for x in R], color=r, lw=2.2, label="Monte Carlo")
        eks.plot(R, [g1.marj_dB(x, su) for x in R], "--", color="#6B6B6B", label="kötümser sınır")
        Ri = g1.GEREKSINIM[su][1]
        eks.plot(Ri, marj_mc(sim, Ri), "o", color=r, ms=6)
        eks.axhline(g1.MARJ_HEDEF, color="black", lw=0.8)
        eks.set(title=su, xlabel="Menzil (m)", ylim=(-15, 45), xlim=(0, sim["R"][-1]))
        eks.legend(loc="upper right", fontsize=7.5)
    ax[0].set_ylabel("Link marjı (dB, optik)")
    ax[0].text(0.5, g1.MARJ_HEDEF - 3.2, "6 dB", fontsize=8)
    return fig


def grafik_gecikme(sims):
    fig, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
    for sim in sims:
        su = sim["su"]
        *_, tau, kum = gecikme(sim, g1.GEREKSINIM[su][1])
        ax.semilogx(np.maximum(tau, 1e-4), 100 * kum, g1.CIZGI[su], color=g1.RENK[su], lw=1.8,
                    label=f"{su}, {g1.GEREKSINIM[su][1]:.0f} m")
    ax.axvline(1e9 / g1.R_BIT, color="black", lw=1)
    ax.text(1e9 / g1.R_BIT * 0.88, 55, "bir bitin süresi:\n100 ns", ha="right", fontsize=8)
    ax.set_xticks([1e-3, 1e-2, 0.1, 1, 10, 100], ["0,001", "0,01", "0,1", "1", "10", "100"])
    ax.set(xlabel="Doğrudan ışığa göre gecikme (ns)", ylabel="O ana kadar gelen ışık (%)", xlim=(1e-3, 200), ylim=(0, 104),
           title="Işığın neredeyse tamamı bir bit süresinden çok önce geliyor")
    ax.legend(loc="lower left", bbox_to_anchor=(0.45, 0.02))
    return fig


def grafik_fov(sims):
    fig, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
    for sim in sims:
        su = sim["su"]
        ax.plot(FOVLAR, fov_analizi(sim, g1.GEREKSINIM[su][1]), g1.CIZGI[su], marker="o", ms=4,
                color=g1.RENK[su], label=f"{su}, {g1.GEREKSINIM[su][1]:.0f} m")
    ax.axhline(0, color="#6B6B6B", lw=0.8)
    ax.set(xlabel="Alıcının yarı görüş açısı (°)", ylabel="Alınan güç, 12° değerine göre (dB)", xticks=FOVLAR,
           title="Görüş açısını genişletmek kazandırmıyor: mercek daha hızlı küçülüyor")
    ax.legend(loc="lower left")
    return fig


# ---------------------------------------------------------------------------
# 6. ANA BÖLÜM
# ---------------------------------------------------------------------------
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    klasor = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sonuclar_C2")
    os.makedirs(klasor, exist_ok=True)
    cizgi, t0 = "-" * 78, time.time()

    print("1) KONTROLLER")
    print(f"   Geri saçılma oranı (90 dereceden büyük): {1 - float(ff_kumulatif(math.pi / 2)):.4f}  (Petzold: 0,0183)")
    print(f"   5 dereceden küçük açıya saçılan pay: %{100 * float(ff_kumulatif(math.radians(5))):.0f}")
    rng = np.random.default_rng(1)
    Wd, _ = foton_izle("Kıyı suyu", 300_000, rng, "yok", dogrudan_say=True)
    j = MENZILLER["Kıyı suyu"].index(4)
    print(f"   Saçılmayan ışık, kıyı 4 m: Monte Carlo / formül = {Wd[j].mean(0)[I12] / dogrudan('Kıyı suyu', 4):.3f}  (1 olmalı)")

    sims = [simulasyon(su) for su in g1.SU]
    print(cizgi + f"\n2) SAÇILMANIN GERÇEK ETKİSİ ({N_FOTON:,} foton/su)".replace(",", "."))
    print(f"   {'Su':<16}{'Menzil':>7}{'Kötümser':>10}{'Katkı':>9}{'MC marj':>10}{'İyimser':>10}{'Hata payı':>11}")
    tablo = []
    for sim in sims:
        su, Ri = sim["su"], g1.GEREKSINIM[sim["su"]][1]
        j = list(sim["R"]).index(Ri)
        i = sim["W"][j, :, I12].argmin()
        hata = 4.343 * sim["se"][j, i, I12] / (sim["W"][j, i, I12] + dogrudan(su, Ri))
        m = marj_mc(sim, Ri)
        print(f"   {su:<16}{Ri:>5.0f} m{g1.marj_dB(Ri, su):>8.1f}dB{katki_dB(sim, Ri):>+7.1f}dB{m:>8.1f}dB"
              f"{g1.marj_dB(Ri, su, 'iyimser'):>8.1f}dB{hata:>8.2f} dB")
        tablo.append([g1.GEREKSINIM[su][0], su, Ri, g1.marj_dB(Ri, su), katki_dB(sim, Ri), m, menzil_mc(sim, 6.0), menzil_mc(sim)])

    print(cizgi + "\n3) YENİ MENZİLLER")
    for sim, t in zip(sims, tablo):
        su = sim["su"]
        print(f"   {su:<16} 6 dB payla {g1.menzil(su, marj=6):5.1f} m -> {t[6]:5.1f} m   |  kopma {g1.menzil(su):5.1f} m -> {t[7]:5.1f} m"
              f"  (iyimser {g1.menzil(su, 'iyimser'):.1f} m)")
    with open(os.path.join(klasor, "C2_menzil_tablosu.csv"), "w", newline="", encoding="utf-8-sig") as f:
        y = csv.writer(f, delimiter=";")
        y.writerow(["ID", "Su", "Istenen_m", "Kotumser_marj_dB", "Sacilma_katkisi_dB", "MC_marj_dB", "Menzil_6dB_m", "Kopma_m"])
        y.writerows([[f"{x:.2f}".replace(".", ",") if isinstance(x, float) else x for x in r] for r in tablo])

    m25 = marj_mc(sims[0], 25.0)
    print(f"   Berrak suda 25 m olsaydı: marj {m25:.1f} dB, 6 dB için {g1.P_ORT * 10 ** ((g1.MARJ_HEDEF - m25) / 10):.1f} W gerekirdi")

    print(cizgi + "\n4) GECİKME: bitler birbirine karışıyor mu? (bit süresi 100 ns)")
    for sim in sims:
        rms, t99, ceza, *_ = gecikme(sim, g1.GEREKSINIM[sim["su"]][1])
        print(f"   {sim['su']:<16} rms {rms:6.2f} ns | ışığın %99'u {t99:6.2f} ns içinde | ceza {ceza:.3f} dB")

    print(cizgi + "\n5) GÖRÜŞ AÇISI: 12 dereceye göre alınan güç [dB]")
    print("   " + " " * 16 + "".join(f"{f:>8.0f}°" for f in FOVLAR))
    for sim in sims:
        print(f"   {sim['su']:<16}" + "".join(f"{x:>+9.1f}" for x in fov_analizi(sim, g1.GEREKSINIM[sim["su"]][1])))

    print(cizgi + "\n6) DEDEKTÖR KARARINA YENİDEN BAKIŞ (Monte Carlo marjıyla)")
    for det in ("APD 5x5 mm", "APD 10x10 mm"):
        ms = [marj_mc(s, g1.GEREKSINIM[s["su"]][1], det=det) for s in sims]
        zs = [en_sig_derinlik_mc(s, "asagi", det) for s in sims]
        print(f"   {det:<13} marj: " + " / ".join(f"{x:.1f}" for x in ms) + " dB | gündüz en sığ derinlik: " + " / ".join(f"{z:.1f}" for z in zs) + " m")

    print(cizgi + "\n6b) MERCEK VERİMİ (3. Gün tasarımı %69,2)")
    eski = g1.ETENDUE_VERIM
    for v in (0.5, 0.7, 0.9):
        g1.ETENDUE_VERIM = v
        print(f"   %{100 * v:.0f}: marj " + " / ".join(f"{marj_mc(s, g1.GEREKSINIM[s['su']][1]):.1f}" for s in sims)
              + f" dB | kıyıda 6 dB payla {menzil_mc(sims[1], 6.0):.1f} m")
    g1.ETENDUE_VERIM = eski

    print(cizgi + "\n7) SAÇILMA FONKSİYONU DEĞİŞİRSE (gereken menzilde marj)")
    for sim in sims:
        hg, Ri = simulasyon(sim["su"], "HG", N_FOTON // 2), g1.GEREKSINIM[sim["su"]][1]
        print(f"   {sim['su']:<16} Fournier-Forand {marj_mc(sim, Ri):5.1f} dB | Henyey-Greenstein {marj_mc(hg, Ri):5.1f} dB")

    print(cizgi + "\n8) SU %30 DAHA KAYIPLI OLSA (a ve b birlikte)")
    for su in g1.SU:
        eski = g1.SU[su]
        g1.SU[su] = dict(a=eski["a"] * 1.3, b=eski["b"] * 1.3)
        kotu = simulasyon(su, n=N_FOTON // 2)
        print(f"   {su:<16} marj {marj_mc(kotu, g1.GEREKSINIM[su][1]):5.1f} dB | 6 dB payla {menzil_mc(kotu, 6.0):.1f} m")
        g1.SU[su] = eski

    print(cizgi + "\n9) EN KÖTÜ DURUM: su %30 daha kayıplı ve kötümser saçılma fonksiyonu (TK-C06)")
    print(f"   {'':<16}{'1 W':>8}{'0,5 W':>8}{'0,25 W':>8}")
    for su in g1.SU:
        eski = g1.SU[su]
        g1.SU[su] = dict(a=eski["a"] * 1.3, b=eski["b"] * 1.3)
        m = marj_mc(simulasyon(su, tur="HG", n=N_FOTON // 2), g1.GEREKSINIM[su][1])
        print(f"   {su:<16}" + "".join(f"{m + 10 * math.log10(P / g1.P_ORT):>8.1f}" for P in (1.0, 0.5, 0.25)) + "  dB")
        g1.SU[su] = eski

    for ad, fig in [("C06_Foton_Yollari", grafik_yollar()), ("C07_Monte_Carlo_Marj", grafik_marj(sims)),
                    ("C08_Gecikme", grafik_gecikme(sims)), ("C09_Gorus_Acisi", grafik_fov(sims))]:
        fig.savefig(os.path.join(klasor, ad + ".png"))
        plt.close(fig)
    print("=" * 78 + f"\nSüre {time.time() - t0:.0f} s. Sonuçlar: {klasor}")


if __name__ == "__main__":
    main()
