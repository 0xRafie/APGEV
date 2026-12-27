# Kode APGCC di APGEV

*File* di folder ini berasal dari [APGCC](https://github.com/AaronCIH/APGCC)
(Chen et al., ECCV 2024) dengan Lisensi MIT (lihat `LICENSE`).

| *File* di sini | Asal di APGCC |
|---|---|
| `encoder.py` | `apgcc/models/Encoder.py` |
| `decoder.py` | `apgcc/models/Decoder.py` |
| `modules.py` | `apgcc/models/modules.py` |
| `matcher.py` | `apgcc/models/matcher.py` |
| `vgg.py` | `apgcc/models/backbones/vgg.py` |
| `criterion.py` | `SetCriterion_Crowd` from `apgcc/models/APGCC.py` |

Perubahan untuk APGEV:

- *Output* terdiri atas tiga kelas: *background*, anoda, dan katoda.
- ReLU setelah *layer* terakhir *classification head* dihapus. Dengan ReLU,
  *logit* kelas tidak bisa bernilai negatif. Akibatnya, *gradient* hilang
  ketika kelas *background* mendominasi.
- *Coordinate grid* mengikuti *device* dari *input*, bukan `.cuda()`.
- *Weights* ImageNet VGG16 di-*load* dari URL torchvision dan bersifat opsional.
- *Decoder* menyimpan *feature*-nya untuk APG *loss* (`apgev/models/apg.py`).
- *Encoder* ResNet, *model builder*, dan *debug print* dihapus.

Modul IFI tetap mengikuti perilaku kode rilis APGCC. Dari empat sudut
*bilinear interpolation*, hanya sudut terakhir yang diteruskan ke *output*.
*Weights* APGEV dilatih dengan perilaku ini.

