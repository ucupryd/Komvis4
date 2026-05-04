# FeatureMatch Vision App

Aplikasi demo lengkap untuk deteksi fitur, robust matching, object recognition, dan image retrieval.

## Struktur

- main.py
- detector_benchmark.py
- robust_matcher.py
- object_recognizer.py
- image_retriever.py
- utils/
- data/
  - templates/
  - database/
  - query/
- results/
- tools/
  - download_images.py

## Setup

1. Buat environment Python 3.8+
2. Install dependency:

```
pip install -r requirements.txt
```

3. Unduh dataset contoh (minimal 10 gambar akan dibuat):

```
python tools/download_images.py
```

## Menjalankan UI

```
python main.py
```

## Catatan

- Semua output visual disimpan otomatis di folder results/.
- Pipeline sudah memiliki penanganan error untuk gambar yang tidak valid.
- Reproducibility: seed diatur pada main.py.
