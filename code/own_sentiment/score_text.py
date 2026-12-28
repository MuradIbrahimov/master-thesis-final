"""Score each oil sentence with FinBERT and VADER and average by report."""

import numpy as np
import pandas as pd

from reports import DATA

MODEL = "ProsusAI/finbert"
MIN_SENTENCES = 5


def finbert(sentences, revision, batch=32):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=revision)
    model.eval()
    labels = [model.config.id2label[i].lower() for i in range(3)]
    order = np.argsort([len(s) for s in sentences])
    out = np.empty((len(sentences), 3))
    with torch.inference_mode():
        for start in range(0, len(order), batch):
            index = order[start : start + batch]
            encoded = tokenizer(
                [sentences[i] for i in index],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            out[index] = model(**encoded).logits.softmax(-1).numpy()
    return pd.DataFrame(out, columns=labels)


def vader(sentences):
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    return [analyzer.polarity_scores(s)["compound"] for s in sentences]


def aggregate(scored):
    scored = scored.assign(
        tone=scored.positive - scored.negative,
        is_negative=scored[["positive", "negative", "neutral"]]
        .idxmax(axis=1)
        .eq("negative"),
    )
    monthly = scored.groupby(["report", "release"], as_index=False).agg(
        sentences=("tone", "size"),
        finbert=("tone", "mean"),
        negative_share=("is_negative", "mean"),
        vader=("vader", "mean"),
    )
    thin = monthly.sentences < MIN_SENTENCES
    monthly.loc[thin, ["finbert", "negative_share", "vader"]] = np.nan
    monthly["finbert_change"] = monthly.finbert.diff()
    return monthly


def main():
    from huggingface_hub import model_info

    text = pd.read_csv(DATA / "sentences.csv")
    pinned = DATA / "finbert_revision.txt"
    if not pinned.is_file():
        pinned.write_text(model_info(MODEL).sha + "\n")
    sentences = text.sentence.tolist()
    scored = text.join(finbert(sentences, pinned.read_text().strip()))
    scored["vader"] = vader(sentences)
    scored.to_csv(
        DATA / "sentence_scores.csv", index=False, float_format="%.6f", lineterminator="\n"
    )
    aggregate(scored).to_csv(
        DATA / "monthly_scores.csv", index=False, float_format="%.8f", lineterminator="\n"
    )


if __name__ == "__main__":
    main()
