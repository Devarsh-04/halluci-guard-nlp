import experiments.tune_scifact as tune_scifact


def test_calibration_uses_only_passages_behind_the_verdict(monkeypatch, capsys):
    base = {"ent": 0.005, "ner": 1.0, "overlap": True, "rr": 9.0}
    claim = {"gold": "CONTRADICTED", "rows": [
        {**base, "con": 0.99, "sim": 0.1}, {**base, "con": 0.7, "sim": 0.9}]}
    monkeypatch.setattr(tune_scifact, "load", lambda *args: [claim])
    tune_scifact.calibration()
    raw = capsys.readouterr().out.split("temperature 1.0")[1].split("temperature")[0]
    assert "| 0.700 |" in raw
