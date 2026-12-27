# APGEV: Auxiliary Point Guidance for Electric Vehicle Batteries

**Prediksi koordinat dan jumlah *endpoint* anoda dan katoda pada citra sinar-X baterai mobil listrik.**

APGEV memprediksi koordinat setiap *endpoint* anoda dan katoda pada citra sinar-X sel baterai. Dari koordinat
itu, APGEV juga menghitung jumlah *plate* anoda dan katoda. APGEV dibangun dengan mengadaptasi *point-based crowd
counting* [APGCC](https://github.com/AaronCIH/APGCC) (Chen et al., ECCV 2024) ke dataset
[PBD5K](https://github.com/NTU-AI4X/X-ray-PBD) (Zhao et al., IJCV 2026).

Repositori untuk Tugas Akhir Program Studi Sains Data, Institut Teknologi Sepuluh Nopember.

## Metode

<p align="center">
  <img src="assets/architecture.png" alt="Arsitektur APGEV" width="900">
</p>

1. **Input.** Sel baterai di-*crop* dari citra sinar-X, lalu di-*resize* ke 320 x 896 piksel. Ukuran ini
   menjaga rasio sel PBD5K yang tinggi.
2. **Arsitektur.** APGEV menggunakan APGCC dengan *encoder* VGG16-BN dan *decoder* IFI. *Output*-nya terdiri
   atas tiga kelas (*background*, anoda, dan katoda), sedangkan APGCC hanya punya satu kelas. *Matching*
   antara *point proposal* dan *ground truth* dilakukan per kelas. *Counting head* pada *feature map*
   terakhir *encoder* memprediksi jumlah anoda dan katoda.
3. **Training.** *Training* menggunakan *Auxiliary Point Guidance* (APG) dan dimulai dari *weights* APGCC
   ShanghaiTech A.
4. **Post-processing.** Tahap ini terdiri atas *confidence filtering*, *class-wise distance-NMS* dengan
   radius relatif terhadap *plate pitch*, *hybrid decode*, *count gate* dari *counting head*, *minimal
   decode*, dan dua koreksi akhir. Semua *threshold* dan radius dipilih hanya pada 450 citra *validation
   set*. Kodenya ada di `apgev/postprocess.py`.

## Hasil

APGEV dievaluasi pada 2.000 citra *test set* PBD5K dengan delapan metrik evaluasi PBD5K. Nilai rata-rata
dihitung per citra, sama seperti Zhao et al. Nilai AL-MAE, CL-MAE, dan OH-MAE dalam satuan 10^-6. Angka
MDCNeXt dihitung dari *file* prediksi yang dirilis Zhao et al.

| Kategori | AN-MAE ↓ | CN-MAE ↓ | AN-ACC ↑ | CN-ACC ↑ | PN-ACC ↑ | AL-MAE ↓ | CL-MAE ↓ | OH-MAE ↓ |
|---|---|---|---|---|---|---|---|---|
| Regular | 0,0194 | 0,0252 | 0,9825 | 0,9767 | 0,9748 | 0,9465 | 0,9266 | 1,0453 |
| Difficult | 0,1709 | 0,1285 | 0,9393 | 0,9534 | 0,9322 | 1,3403 | 1,2556 | 1,3359 |
| Tough | 0,3127 | 0,2870 | 0,7838 | 0,7786 | 0,7181 | 1,9935 | 1,5552 | 1,4502 |
| **Rata-rata (APGEV)** | **0,1870** | **0,1635** | **0,8900** | **0,8915** | **0,8600** | 1,4518 | 1,2644 | 1,2882 |
| Rata-rata (MDCNeXt) | 0,3005 | 0,4645 | 0,8375 | 0,8705 | 0,7705 | **1,1816** | **1,2625** | **1,0694** |

APGEV lebih akurat dalam menghitung jumlah *plate*, sedangkan MDCNeXt lebih presisi dalam menempatkan
*endpoint*. Pada *file* anotasi PBD5K, `neg` adalah anoda dan `pos` adalah katoda.

## Instalasi

```bash
git clone https://github.com/0xRafie/APGEV.git
cd APGEV
pip install -r requirements.txt   # Python 3.10 ke atas
```

## Dataset dan *weights*

- **PBD5K:** download dari [repositori PBD5K](https://github.com/NTU-AI4X/X-ray-PBD) tanpa mengubah struktur
  foldernya (`train_data/`, `PBD5K_test_data/`).
- **Weights APGCC ShanghaiTech A:**
  [SHHA_best.pth](https://drive.google.com/file/d/1pEvn5RrvmDqVJUDZ4c9-rCJcl2I7bRhu/view?usp=sharing)
  dari repositori APGCC. *File* ini hanya dibutuhkan untuk *training* tahap 1.
- **Weights APGEV:** [apgev_final.pt](https://github.com/0xRafie/APGEV/releases/download/v1.0.0/apgev_final.pt)
  (74 MB).

## Penggunaan

**Evaluasi** pada *test set*:

```bash
python -m apgev.evaluate --data /path/to/PBD5K --weights apgev_final.pt --out results/
```

**Prediksi** untuk satu citra:

```python
import yaml
from apgev.models import APGEV, load_weights
from apgev.infer import predict_image
from apgev.train import postprocess_config

cfg = yaml.safe_load(open("configs/apgev.yaml"))
model = APGEV(cfg["model"])
load_weights(model, "apgev_final.pt")
out = predict_image(model, "frame.png", postprocess_config(cfg), crop_mask="frame_mask.png")
print(len(out["anode"]), len(out["cathode"]))   # jumlah plate. out["anode"] berisi (x, y) tiap endpoint
```

**Training** dua tahap, sama seperti model yang dilaporkan:

```bash
# tahap 1: 70 epoch dari weights ShanghaiTech A dengan learning rate konstan
python -m apgev.train --data /path/to/PBD5K --stage 1 --init SHHA_best.pth --out runs/stage1
# tahap 2: lanjut dari tahap 1, learning rate turun linear selama 20 epoch, dihentikan setelah epoch 14
python -m apgev.train --data /path/to/PBD5K --stage 2 --init runs/stage1/final.pt --out runs/stage2
```

Model yang dilaporkan dilatih dengan 3.000 citra pada *training set*. Opsi `--split train --val-every 5`
memisahkan 450 citra *validation set* dan mengevaluasinya selama *training*.

**Notebook:** `notebooks/apgev.ipynb` menjalankan seluruh *pipeline* di Kaggle atau Colab.

**Demo web:** *upload* citra sinar-X atau pilih salah satu dari delapan sampel PBD5K. Demo lalu menampilkan
*endpoint*, jumlah *plate*, dan *overhang* setiap katoda. Panduannya ada di `demo/README.md`.

```bash
pip install -r demo/requirements.txt
python demo/backend/app.py            # http://127.0.0.1:8000
```

## Struktur repositori

```
configs/apgev.yaml        konfigurasi model, data, training, dan post-processing
apgev/data.py             loading PBD5K, crop, resize, dan horizontal flip
apgev/models/             arsitektur APGEV, counting head, APG loss, dan kode APGCC (apgcc/)
apgev/postprocess.py      mengubah point proposal menjadi satu rantai endpoint per kelas
apgev/metrics.py          delapan metrik evaluasi PBD5K
apgev/infer.py            point proposal dan prediksi untuk batch atau satu citra
apgev/train.py            training dua tahap
apgev/evaluate.py         evaluasi pada test set
notebooks/apgev.ipynb     pipeline lengkap, dari input sampai metrik
notebooks/train.ipynb     training ulang dua tahap
notebooks/eda.ipynb       analisis deskriptif PBD5K
demo/                     demo web: backend FastAPI, frontend, dan 8 citra sampel
```

## Atribusi

Kode arsitektur di `apgev/models/apgcc/` berasal dari [APGCC](https://github.com/AaronCIH/APGCC) dengan
Lisensi MIT. Perhitungan metrik mengikuti *scorer*
PBD5K di [X-ray-PBD](https://github.com/NTU-AI4X/X-ray-PBD).

## Lisensi

Lisensi MIT. Lihat `LICENSE`.
