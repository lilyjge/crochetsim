# /// script
# requires-python = ">=3.11"
# dependencies = ["nltk==3.9.2", "rouge-score==0.1.2", "sacrebleu==2.5.1", "pillow"]
# ///
"""Task C sentence metrics, following upstream eval_task_c.py."""

import json
from hashlib import sha256
from statistics import mean

from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score.rouge_scorer import RougeScorer
from run import LOCAL, SAMPLE
from sacrebleu.metrics import CHRF


def main():
    test = json.loads((LOCAL / "test.json").read_text())
    rouge = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    chrf = CHRF()
    scores = {}
    hashes = {}
    for i in SAMPLE:
        ref = test[i]["instructions"]
        ref = (" ".join(ref) if isinstance(ref, list) else ref).strip()
        raw = (LOCAL / str(i) / "pattern.txt").read_bytes()
        hashes[i] = sha256(raw).hexdigest()
        gen = raw.decode().strip()
        scores[i] = {
            "BLEU": sentence_bleu(
                [ref.split()],
                gen.split(),
                smoothing_function=SmoothingFunction().method1,
            ),
            **{key: value.fmeasure for key, value in rouge.score(ref, gen).items()},
            "chrF": chrf.sentence_score(gen, [ref]).score,
        }
    averages = {k: mean(row[k] for row in scores.values()) for k in scores[SAMPLE[0]]}
    print(averages)
    (LOCAL / "scores.json").write_text(
        json.dumps({"mean": averages, "items": scores, "hashes": hashes}, indent=2)
    )


if __name__ == "__main__":
    main()
