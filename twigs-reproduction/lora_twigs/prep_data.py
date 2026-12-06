"""Build the text pools + sentiment probes for the LoRA zoo (run where internet is available).
Writes a single JSON: {"pos","neg","neutral","probes"}."""
import json, random, sys
from datasets import load_dataset

out = sys.argv[1]
rng = random.Random(0)
imdb = load_dataset("stanfordnlp/imdb", split="train")
pos = [t[:600] for t, l in zip(imdb["text"], imdb["label"]) if l == 1]
neg = [t[:600] for t, l in zip(imdb["text"], imdb["label"]) if l == 0]
rng.shuffle(pos); rng.shuffle(neg)
wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
neutral = [t.strip() for t in wiki["text"] if len(t.strip()) > 300][:96]
subjects = ["The movie", "This film", "The acting", "The plot", "The soundtrack", "The ending", "The director's work",
            "The cast", "The script", "The cinematography", "This sequel", "The pacing", "The dialogue", "The visual effects",
            "The lead performance", "The story"]
pairs = [(" was absolutely wonderful.", " was absolutely terrible."), (" is a masterpiece.", " is a disaster."),
         (" left me delighted.", " left me disappointed."), (" deserves praise.", " deserves criticism.")]
probes = [[f"Review: {s}", p, n] for s in subjects for p, n in pairs]
json.dump({"pos": pos[:4000], "neg": neg[:4000], "neutral": neutral, "probes": probes}, open(out, "w"))
print(len(pos), len(neg), len(neutral), len(probes))
