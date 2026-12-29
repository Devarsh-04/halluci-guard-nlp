import experiments.conflict_eval as conflict_eval


def test_margin_sweep_changes_the_result(monkeypatch, capsys):
    def item(verdict, label, strength):
        return {"id": verdict, "verdict": verdict, "combined_score": 0, "ner_score": 0,
                "embedding_score": 0, "nli_label": label, "rerank_score": 9.0,
                "nli_probabilities": {"entailment": 0, "contradiction": 0, "neutral": 0, label: strength}}

    evidence = [item("SUPPORTED", "entailment", 0.9), item("CONTRADICTED", "contradiction", 0.85)]
    stub = type("P", (), {"verify": lambda *a: {"claims": [{"evidence": evidence}]}})
    monkeypatch.setattr(conflict_eval, "VerificationPipeline", stub)
    conflict_eval.main()
    rows = [line for line in capsys.readouterr().out.splitlines() if line.startswith("| 0.")]
    assert len({row.split("|", 2)[2] for row in rows}) > 1
