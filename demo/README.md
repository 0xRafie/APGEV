# Demo web APGEV

Demo ini menerima satu citra sinar-X sel baterai. Dari citra itu, demo mendeteksi *endpoint* anoda dan
katoda, menghitung jumlah *plate*, dan mengukur *overhang* setiap katoda. *Backend*-nya memanggil fungsi
`apgev` yang sama dengan `python -m apgev.evaluate`.

```
demo/
  backend/app.py        server FastAPI: halaman, citra sampel, dan /api/predict
  backend/pipeline.py   inference satu citra dengan package apgev
  frontend/             landing page (landing.html) dan aplikasi (index.html)
  samples/              8 citra PBD5K dengan label: 6 citra test set dan 2 crop tinggi dari training set
  Dockerfile            container untuk demo
```

## Menjalankan di komputer lokal

Jalankan dari folder utama repositori. Letakkan `apgev_final.pt` dari
[rilis v1.0.0](https://github.com/0xRafie/APGEV/releases/tag/v1.0.0) di folder yang sama.

```bash
pip install -r demo/requirements.txt
python demo/backend/app.py            # http://127.0.0.1:8000 (landing page), /app (aplikasi)
```

Model berjalan di CPU. *Inference* satu citra butuh sekitar 1 detik.

## Menjalankan dengan Docker

```bash
docker build -f demo/Dockerfile -t apgev-demo .
docker run -p 8000:8000 apgev-demo
```

## Konfigurasi

| Variabel | *Default* | Fungsi |
|---|---|---|
| `APGEV_WEIGHTS` | `apgev_final.pt` | *checkpoint* yang di-*load* |
| `HOST`, `PORT` | `127.0.0.1`, `8000` | alamat server |
| `BS_IDLE_UNLOAD` | `600` | lama waktu tanpa deteksi (detik) sebelum model dilepas dari memori. Nilai `0` membuat model tetap di memori |
| `BS_ORIGINS` | kosong | *origin* yang diizinkan oleh CORS, bila *frontend* berjalan di alamat lain |

Setiap *upload* dibatasi 15 MB dan 25 juta piksel. Satu alamat IP dapat menjalankan paling banyak 20 deteksi
per 10 menit. Citra yang di-*upload* hanya diproses di memori dan tidak disimpan.
