"""Inference extracted from v5 research notebook cells 25 and 37."""

import math
import re


NLI_LABELS = ("contradiction", "entailment", "neutral")
CONFLICT_MARGIN = 0.95
CONTRADICTION_THRESHOLD = 0.6
MIN_CONTRADICTION_SIMILARITY = 0.5
CONFLICT_MIN_RELEVANCE = 4.0
RETRIEVED_CONTRADICTION_THRESHOLD = 0.95
RETRIEVED_MIN_SIMILARITY = 0.6
RETRIEVED_MIN_RELEVANCE = 4.0
RETRIEVED_MIN_SUPPORT_RELEVANCE = -2.0
RETRIEVED_CONFLICT_MARGIN = 0.99
RETRIEVED_TOP_K = 5
STRONG_CONTRADICTION = 0.999
STRONG_CONTRADICTION_SIMILARITY = 0.5
STRONG_CONTRADICTION_RELEVANCE = 3.0
CONFIDENCE_TEMPERATURE = 2.6
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"


class VerificationInputError(ValueError):
    pass


class EvidenceTooLong(VerificationInputError):
    pass


def split_sentence(sentence):
    root = sentence.root
    coordinated = any(token.dep_ == "cc" for token in sentence)
    scope_words = {
        "no", "not", "never", "neither", "nor", "without", "or", "either",
        "both", "may", "might", "could", "would", "should", "can", "must",
        "will", "shall", "only", "always", "sometimes", "probably", "than",
        "respectively", "reportedly", "allegedly", "apparently", "possibly",
        "n't", "n\u2019t",
    }
    conditional = any(token.lower_ in {"if", "unless", "whether"}
                      or token.dep_ == "advcl" for token in sentence)
    unsafe_scope = conditional or (
        coordinated and any(token.lower_ in scope_words or token.is_quote
                            for token in sentence)
    )
    held = {
        "start_char": sentence.start_char,
        "end_char": sentence.end_char,
        "text": sentence.text.strip(),
        "review_required": unsafe_scope,
        "extraction_note": (
            "Kept together to preserve negation, alternatives, comparison, "
            "quotation, or conditional scope. Review this statement as written."
            if unsafe_scope else None
        ),
    }
    if unsafe_scope or not sentence.doc.has_annotation("DEP"):
        return [held]

    subject = next((child for child in root.children
                    if child.dep_ in {"nsubj", "nsubjpass"}), None)
    units = [root, *(token for token in root.conjuncts
                     if token.pos_ in {"VERB", "AUX"})]
    adjective_mode = False
    if len(units) == 1 and root.lemma_ == "be":
        adjective = next((child for child in root.children
                          if child.dep_ == "acomp" and child.pos_ == "ADJ"), None)
        if adjective is not None:
            adjectives = [adjective, *adjective.conjuncts]
            if len(adjectives) > 1 and all(t.pos_ == "ADJ" for t in adjectives):
                units = adjectives
                adjective_mode = True
    units.sort(key=lambda token: token.i)
    if len(units) < 2 or subject is None:
        if coordinated and any(t.dep_ == "conj" and t.pos_ != "PROPN"
                               for t in sentence):
            held.update(
                review_required=True,
                extraction_note=(
                    "The coordination could not be split safely; checked as written."
                ),
            )
        return [held]

    boundaries = []
    for previous, unit in zip(units, units[1:]):
        conjunctions = [token for token in sentence
                        if previous.i < token.i < unit.i and token.dep_ == "cc"]
        if not conjunctions or conjunctions[-1].lower_ not in {"and", "but"}:
            return [{
                **held, "review_required": True,
                "extraction_note": (
                    "The coordination could not be split safely; checked as written."
                ),
            }]
        boundaries.append(conjunctions[-1])

    subject_text = sentence.doc[subject.left_edge.i:subject.right_edge.i + 1].text
    subject_text = re.sub(r"^\W+", "", subject_text)
    auxiliaries = " ".join(child.text for child in root.children
                           if child.dep_ in {"aux", "auxpass"})
    pieces = []
    for index, unit in enumerate(units):
        start = (
            sentence.start_char if index == 0
            else boundaries[index - 1].idx + len(boundaries[index - 1])
        )
        end = sentence.end_char if index == len(units) - 1 else boundaries[index].idx
        raw = sentence.doc.text[start:end]
        text = raw.strip().rstrip(",;").rstrip()
        start += len(raw) - len(raw.lstrip())
        prefix = ""
        own_subject = any(child.dep_ in {"nsubj", "nsubjpass"}
                          for child in unit.children)
        if index and (adjective_mode or not own_subject):
            prefix = subject_text
            if adjective_mode:
                prefix += " " + " ".join(
                    part for part in (auxiliaries, root.text) if part
                )
            elif unit.tag_ in {"VBN", "VBG", "VB"} and auxiliaries:
                prefix += " " + auxiliaries
            prefix += " "
        pieces.append({
            "start_char": start, "end_char": start + len(text),
            "text": prefix + text + ("" if text.endswith((".", "!", "?")) else "."),
            "review_required": False,
            "extraction_note": (
                "Split from a compound sentence; the shared subject or "
                "auxiliary was restored."
                if prefix else "Split at a conjunction between separate statements."
            ),
        })
    return pieces


def extract_claims(answer_doc):
    claims = []
    for sentence in answer_doc.sents:
        for piece in split_sentence(sentence):
            if not any(char.isalnum() for char in piece["text"]):
                continue
            source = answer_doc.text[piece["start_char"]:piece["end_char"]]
            start = piece["start_char"] + len(source) - len(source.lstrip())
            source = source.strip()
            claims.append({
                **piece, "id": f"claim_{len(claims) + 1}",
                "start_char": start, "end_char": start + len(source),
                "source_text": source,
            })
    if not claims:
        raise VerificationInputError("The answer contains no verifiable sentences.")
    if len(claims) > 20:
        raise VerificationInputError("Supply an answer with at most 20 claims.")
    return claims


def aggregate_verdict(claims):
    verdicts = {claim["verdict"] for claim in claims}
    if "CONFLICTING_EVIDENCE" in verdicts:
        return "CONFLICTING_EVIDENCE"
    if "CONTRADICTED" in verdicts:
        return "CONTRADICTED"
    if "INSUFFICIENT_EVIDENCE" in verdicts:
        return "INSUFFICIENT_EVIDENCE"
    return "SUPPORTED"


def numbers_in(text):
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))}


def contradiction_counts(probability, similarity, relevance, retrieved):
    if not retrieved:
        return similarity >= MIN_CONTRADICTION_SIMILARITY
    return (
        similarity >= RETRIEVED_MIN_SIMILARITY and relevance >= RETRIEVED_MIN_RELEVANCE
    ) or (
        probability >= STRONG_CONTRADICTION
        and similarity >= STRONG_CONTRADICTION_SIMILARITY
        and relevance >= STRONG_CONTRADICTION_RELEVANCE
    )


def calibrated(probabilities, label, temperature=CONFIDENCE_TEMPERATURE):
    logits = {name: math.log(max(value, 1e-9)) / temperature
              for name, value in probabilities.items()}
    top = max(logits.values())
    return math.exp(logits[label] - top) / sum(math.exp(x - top) for x in logits.values())


def source_page(item):
    """The document a retrieved passage came from: its id without the window
    suffix (":3") and without a trailing chunk number ("-012")."""
    return re.sub(r"-\d+$", "", item["id"].rsplit(":", 1)[0])


def passage_strength(item):
    label = "entailment" if item["verdict"] == "SUPPORTED" else "contradiction"
    return item["nli_probabilities"][label]


def resolve_evidence(evidence, margin=CONFLICT_MARGIN, ranked=False):
    """With ranked=True the evidence is ordered by relevance: the most relevant
    committed passage leads, and a conflict needs it and a relevant opposing
    passage from the same source page to both reach the margin."""
    supported = [item for item in evidence if item["verdict"] == "SUPPORTED"]
    contradicted = [item for item in evidence if item["verdict"] == "CONTRADICTED"]
    inconclusive_count = len(evidence) - len(supported) - len(contradicted)
    overruled = 0
    if supported and contradicted:
        if ranked:
            lead = next(i for i in evidence if i["verdict"] in ("SUPPORTED", "CONTRADICTED"))
            opposing = supported if lead["verdict"] == "CONTRADICTED" else contradicted
            conflict = passage_strength(lead) >= margin and any(
                passage_strength(i) >= margin and i["rerank_score"] >= RETRIEVED_MIN_RELEVANCE
                and source_page(i) == source_page(lead)
                for i in opposing
            )
            if not conflict:
                overruled = len(opposing)
                if lead["verdict"] == "SUPPORTED":
                    contradicted = []
                else:
                    supported = []
        else:
            relevant = lambda i: i.get("rerank_score", math.inf) >= CONFLICT_MIN_RELEVANCE
            support_strength = max(passage_strength(i) for i in supported)
            contradiction_strength = max(passage_strength(i) for i in contradicted)
            conflict = all(
                any(relevant(i) and passage_strength(i) >= margin for i in side)
                for side in (supported, contradicted)
            )
            if not conflict:
                overruled = len(contradicted if support_strength > contradiction_strength
                                else supported)
                if support_strength > contradiction_strength:
                    contradicted = []
                else:
                    supported = []

    def passage_count(count):
        return f"{count} passage{'s' if count != 1 else ''}"

    def passage_action(count, singular, plural):
        return f"{passage_count(count)} {singular if count == 1 else plural}"

    inconclusive_summary = passage_action(
        inconclusive_count, "is inconclusive", "are inconclusive"
    )

    if supported and contradicted:
        verdict = "CONFLICTING_EVIDENCE"
        explanation = (
            f"{passage_action(len(supported), 'supports', 'support')} this claim, "
            f"{passage_action(len(contradicted), 'contradicts', 'contradict')} it, "
            f"and {inconclusive_summary}. Review the "
            "sources; their authority is not assessed."
        )
    elif supported:
        verdict = "SUPPORTED"
        explanation = (
            f"{passage_action(len(supported), 'supports', 'support')} this claim; "
            + (f"{passage_action(overruled, 'contradicts', 'contradict')} it but "
               "did not outweigh the support, and " if overruled else
               "none of the assessed passages contradicts it, and ")
            + f"{inconclusive_summary}."
        )
    elif contradicted:
        verdict = "CONTRADICTED"
        explanation = (
            f"{passage_action(len(contradicted), 'contradicts', 'contradict')} "
            "this claim; "
            + (f"{passage_action(overruled, 'supports', 'support')} it but "
               "did not outweigh the contradiction, and " if overruled else
               "none of the assessed passages supports it, and ")
            + f"{inconclusive_summary}."
        )
    else:
        verdict = "INSUFFICIENT_EVIDENCE"
        explanation = (
            "None of the supplied passages clearly supports or contradict this "
            f"claim; {inconclusive_summary}."
        )
    representative = (supported or contradicted or evidence)[0]
    confidence = None
    if verdict == "SUPPORTED":
        confidence = max(calibrated(i["nli_probabilities"], "entailment") for i in supported)
    elif verdict == "CONTRADICTED":
        confidence = max(calibrated(i["nli_probabilities"], "contradiction") for i in contradicted)
    return {
        **{key: representative[key] for key in (
            "combined_score", "ner_score", "embedding_score",
            "nli_label", "nli_probabilities",
        )},
        "verdict": verdict, "explanation": explanation, "confidence": confidence,
        "verified_evidence_id": representative["id"],
    }


def score_verification(ner, probabilities, similarity,
                       contradiction_threshold=CONTRADICTION_THRESHOLD):
    scores = dict(zip(NLI_LABELS, probabilities, strict=True))
    label = max(scores, key=scores.get)
    combined = 0.2 * ner + 0.5 * scores["entailment"] + 0.3 * similarity
    if label == "contradiction" and scores[label] >= contradiction_threshold:
        verdict = "CONTRADICTED"
    elif label == "entailment":
        verdict = "SUPPORTED"
    else:
        verdict = "INSUFFICIENT_EVIDENCE"
    return {
        "verdict": verdict,
        "combined_score": combined,
        "ner_score": ner,
        "embedding_score": similarity,
        "nli_label": label,
        "nli_probabilities": scores,
    }


def entity_number_score(source_doc, answer_doc):
    source_entities = {(e.text.lower().strip(), e.label_) for e in source_doc.ents}
    answer_entities = {(e.text.lower().strip(), e.label_) for e in answer_doc.ents}
    pattern = r"\b\d+(?:,\d+)*(?:\.\d+)?\b"
    source_numbers = set(re.findall(pattern, source_doc.text))
    answer_numbers = set(re.findall(pattern, answer_doc.text))
    total = len(answer_entities) + len(answer_numbers)
    unsupported = len(answer_entities - source_entities)
    unsupported += len(answer_numbers - source_numbers)
    return max(0.0, 1.0 - unsupported / total) if total else 1.0


class VerificationPipeline:
    def __init__(self, nli_model=NLI_MODEL):
        import spacy
        import torch
        from sentence_transformers import CrossEncoder, SentenceTransformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.nlp = spacy.load("en_core_web_sm")
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        self.reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(nli_model)
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(
            nli_model
        ).eval()
        self.label_indices = [
            next(i for i, name in self.nli_model.config.id2label.items()
                 if name.lower() == label)
            for label in NLI_LABELS
        ]

    def verify(self, question, answer, evidence, retrieved=False):
        import numpy as np

        claims = ([{"id": "claim_1", "text": answer}] if retrieved
                  else extract_claims(self.nlp(answer)))
        texts = [item["text"] for item in evidence]
        embeddings = self.encoder.encode(texts, normalize_embeddings=True)
        claim_embeddings = self.encoder.encode(
            [claim["text"] for claim in claims], normalize_embeddings=True
        )
        query_embeddings = self.encoder.encode(
            [f"{question}\n{claim['text']}" for claim in claims],
            normalize_embeddings=True,
        )
        scores = query_embeddings @ embeddings.T
        indices = np.argsort(-scores, axis=1)
        evidence_indices = {item["id"]: i for i, item in enumerate(evidence)}
        source_docs = list(self.nlp.pipe(texts))
        claim_docs = list(self.nlp.pipe([claim["text"] for claim in claims]))

        for claim_index, claim in enumerate(claims):
            candidates = [
                {**evidence[int(i)],
                 "retrieval_score": float(scores[claim_index, i])}
                for i in indices[claim_index]
            ]
            rerank_scores = self.reranker.predict(
                [(claim["text"], item["text"]) for item in candidates]
            )
            for item, score in zip(candidates, rerank_scores, strict=True):
                item["rerank_score"] = float(score)
            candidates.sort(key=lambda item: item["rerank_score"], reverse=True)
            if retrieved:
                candidates = candidates[:RETRIEVED_TOP_K]
            for candidate in candidates:
                inputs = self.tokenizer(
                    candidate["text"], claim["text"],
                    return_tensors="pt", truncation=False,
                )
                if inputs["input_ids"].shape[1] > 512:
                    raise EvidenceTooLong(
                        f"Passage {candidate['id']} and {claim['id']} exceed "
                        "the NLI token limit (512). Supply shorter passages "
                        "or a shorter statement."
                    )
                with self.torch.inference_mode():
                    probs = self.nli_model(**inputs).logits.softmax(dim=-1)[0]
                ordered_probs = [float(probs[i]) for i in self.label_indices]
                evidence_index = evidence_indices[candidate["id"]]
                ner = entity_number_score(
                    source_docs[evidence_index], claim_docs[claim_index]
                )
                similarity = float(np.clip(
                    np.dot(embeddings[evidence_index], claim_embeddings[claim_index]),
                    -1.0, 1.0,
                ))
                candidate.update(score_verification(
                    ner, ordered_probs, similarity,
                    RETRIEVED_CONTRADICTION_THRESHOLD if retrieved
                    else CONTRADICTION_THRESHOLD,
                ))
                candidate["explanation"] = {
                    "SUPPORTED": (
                        "This passage supports the claim under the model's checks."
                    ),
                    "CONTRADICTED": (
                        "The model finds this passage inconsistent with the claim."
                    ),
                    "INSUFFICIENT_EVIDENCE": (
                        "This passage does not establish sufficient support "
                        "or a clear contradiction."
                    ),
                }[candidate["verdict"]]
                irrelevant = (
                    candidate["verdict"] == "CONTRADICTED"
                    and not contradiction_counts(
                        candidate["nli_probabilities"]["contradiction"], similarity,
                        candidate["rerank_score"], retrieved)
                ) or (
                    retrieved and candidate["verdict"] == "SUPPORTED"
                    and (candidate["rerank_score"] < RETRIEVED_MIN_SUPPORT_RELEVANCE
                         or not numbers_in(claim["text"]) <= numbers_in(candidate["text"]))
                )
                if irrelevant:
                    candidate.update(
                        verdict="INSUFFICIENT_EVIDENCE",
                        explanation=(
                            "This passage is not relevant enough to the claim "
                            "for its verdict to count."
                        ),
                    )
            claim.update(**resolve_evidence(
                candidates,
                RETRIEVED_CONFLICT_MARGIN if retrieved else CONFLICT_MARGIN,
                ranked=retrieved,
            ), evidence=candidates)

        return {"verdict": aggregate_verdict(claims), "claims": claims}
