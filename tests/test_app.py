"""UI Streamlit dijalankan headless lewat AppTest: render, klik Prediksi, tidak ada exception."""
import pytest
from streamlit.testing.v1 import AppTest


def test_app_renders_and_predicts():
    at = AppTest.from_file("app/app.py", default_timeout=180).run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert 'Probabilitas "yes"' not in labels  # belum ada hasil sebelum tombol ditekan

    at.button[0].click().run()
    assert not at.exception
    prob = [m for m in at.metric if m.label == 'Probabilitas "yes"']
    pred = [m for m in at.metric if m.label == "Prediksi"]
    assert prob and pred
    assert 0.0 <= float(prob[0].value) <= 1.0
    assert pred[0].value in {"YES", "NO"}


def test_patokan_bawaan():
    """Patokan README §7 tes 1: semua nilai bawaan -> p 0,2164 -> NO.

    Kalau angka ini bergeser jauh, yang berubah adalah kolom/scaler/model — bukan tampilan.
    """
    at = AppTest.from_file("app/app.py", default_timeout=180).run()
    at.button[0].click().run()
    assert not at.exception
    prob = next(m for m in at.metric if m.label == 'Probabilitas "yes"')
    pred = next(m for m in at.metric if m.label == "Prediksi")
    assert float(prob.value) == pytest.approx(0.2164, abs=0.001)
    assert pred.value == "NO"
