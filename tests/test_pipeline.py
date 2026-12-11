import pytest
import numpy as np

from src.pipeline import predict_one


class DummyModel:
    def predict_proba(self, texts):
        return np.array([[0.7, 0.3] for _ in texts])


def test_predict_returns_model_result():
    result = predict_one(DummyModel(), "hello")
    assert result["label"] == "Legítimo probable"
    assert result["spam_probability"] == pytest.approx(0.3)


@pytest.mark.parametrize("text", ["", "   "])
def test_rejects_empty_text(text):
    with pytest.raises(ValueError):
        predict_one(DummyModel(), text)


def test_rejects_text_over_limit():
    with pytest.raises(ValueError):
        predict_one(DummyModel(), "x" * 5001)

