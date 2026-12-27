# Su Altı Optik Haberleşme

Deniz tabanındaki bir ölçüm istasyonu, topladığı veriyi üstünde duran su altı robotuna (ROV) kablosuz olarak yeşil ışıkla gönderiyor. Bu projede o sistemi tasarladım: gereksinimleri yazdım, ışığın suda ne kadar kaybolduğunu hesapladım, verici ve alıcı merceklerini tasarladım.

Tek kişilik bir öğrenci projesi. Sonuçlar hesap ve simülasyona dayanıyor, havuzda veya denizde test yapılmadı.

## Sistem nasıl çalışıyor?

```mermaid
flowchart LR
    subgraph IST[Deniz tabanındaki istasyon]
        A[Veri] --> B[LED sürücü] --> C[4 yeşil LED] --> D[Verici mercekleri] --> E[Pencere]
    end
    E -->|525 nm yeşil ışık| F
    subgraph ROV[Su altı robotu]
        F[Basınç camı] --> G[Renk filtresi] --> H[Alıcı merceği] --> I[APD dedektör] --> J[Yükselteç] --> K[Veri]
    end
```

## Sonuçlar

Hedef, 10 Mbit/s hızla 1 GB veriyi 20 dakikadan kısa sürede aktarmak. Hesaplanan süre 17,8 dakika.

| Su | Mesafe | Kalan güvenlik payı | İstenen |
|---|---|---|---|
| Berrak okyanus | 15 m | 10,3 dB | 6 dB |
| Kıyı suyu | 10 m | 11,0 dB | 6 dB |
| Bulanık liman | 3 m | 20,1 dB | 6 dB |

Hesaplarda verici ve alıcının ikisi de 10° yanlış yöne bakıyor, çünkü ROV akıntıda sallanıyor.

![Mesafeye göre güvenlik payı](02_link_modeli/sonuclar_C2/C07_Monte_Carlo_Marj.png)

Grafikte nokta istenen mesafeyi, yatay çizgi 6 dB sınırını gösteriyor. Kötümser sınır, saçılan bütün ışığı kayıp sayıyor. Gerçekte bir kısmı yine alıcıya ulaşıyor, bunu her su için 400.000 ışık parçacığını tek tek izleyerek hesapladım.

## Neler yaptım?

- **Gereksinimler (Excel):** 18 gereksinim, 12 tasarım kararı, risk listesi ve link hesabı.
- **Link hesabı (Python):** LED'den dedektöre kadar bütün kayıplar, gürültü, güneş ışığı ve saçılma.
- **Alıcı merceği (Zemax):** Dört mercek, 25 mm açıklık. Suda 12°'ye kadar gelen ışığı 10x10 mm'lik dedektöre topluyor.
- **Verici merceği (Zemax):** Dört LED'in her birinin önünde bir mercek. Işığı 10°'lik koniye topluyor.
- **Üretim hataları (Python):** İki mercek için de 1000 rastgele üretim denedim.

![Alıcı merceği](02_link_modeli/sonuclar_C3/C10_Alici_Kesit.png)

## Klasörler

- `01_gereksinimler`: gereksinimler ve link hesabı
- `02_link_modeli`: Python kodları, grafikler ve kod çıktıları
- `03_optik_tasarim`: Zemax dosyaları

Kodları çalıştırmak için:

```
pip install numpy matplotlib
cd 02_link_modeli
python su_alti_optik_link.py
python monte_carlo_sacilma.py
python alici_mercegi.py
python verici_mercegi.py
```

## Eksikler

- Suyun değerleri literatürden alındı, ölçülmedi.
- Kıyı suyunda gündüz, güneş yüzünden 11 m'den sığda istenen pay sağlanmıyor.
- LED'in 10 Mbit/s hıza yetişip yetişmediği veri sayfasında yazmıyor, ölçülmesi gerekiyor.
- Elektronik devre ve basınca dayanıklı gövde henüz tasarlanmadı.
