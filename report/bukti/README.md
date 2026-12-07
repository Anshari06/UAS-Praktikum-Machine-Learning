# Bukti

Simpan bukti tertulis di sini supaya angka di laporan bisa dipertanggungjawabkan:

- `pjmk_target_85.png` — screenshot/chat jawaban PJMK: target akurasi > 85% cukup **minimal salah satu** dari 6 skenario (tanggal 2026-12-06).
- `pytest.txt` — output `pytest -q` final (setelah Run F1).
- Screenshot lain yang relevan (persetujuan topik, dsb.).

Cara menyimpan output pytest:

```powershell
.venv\Scripts\python -m pytest -q *> report\bukti\pytest.txt
```
