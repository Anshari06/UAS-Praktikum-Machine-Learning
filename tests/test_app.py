"""UI Streamlit dijalankan headless lewat AppTest: render, klik Prediksi, tidak ada exception."""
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
