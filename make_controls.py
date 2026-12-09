"""Write the fixed text, label and gold word before any model inference."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent

# Lexical labels and polarity shifts are specified by the experimental protocol.
NEGATION = [
    ("movie", "delightful", 1), ("film", "heartwarming", 1),
    ("story", "compelling", 1), ("documentary", "informative", 1),
    ("comedy", "hilarious", 1), ("thriller", "spellbinding", 1),
    ("movie", "awful", 0), ("film", "boring", 0),
    ("story", "disappointing", 0), ("documentary", "pointless", 0),
    ("comedy", "stale", 0), ("thriller", "predictable", 0),
]
DEGREE = [
    ("movie", "entertaining"), ("film", "watchable"), ("story", "interesting"),
    ("documentary", "engaging"), ("comedy", "amusing"), ("thriller", "suspenseful"),
    ("movie", "enjoyable"), ("film", "convincing"), ("story", "coherent"),
    ("documentary", "informative"), ("comedy", "funny"), ("thriller", "absorbing"),
]
CONTRAST = [
    ("acting", "excellent", "dialogue", "wooden"),
    ("story", "engrossing", "ending", "disappointing"),
    ("soundtrack", "beautiful", "pacing", "sluggish"),
    ("cast", "charming", "script", "tedious"),
    ("premise", "imaginative", "execution", "clumsy"),
    ("production", "polished", "direction", "uninspired"),
    ("humor", "hilarious", "dialogue", "tiresome"),
    ("opening", "captivating", "ending", "unsatisfying"),
    ("editing", "inventive", "acting", "unconvincing"),
    ("visuals", "stunning", "story", "pointless"),
    ("film", "rewatchable", "sequel", "unwatchable"),
    ("performances", "memorable", "characters", "irritating"),
]


def add(rows, family, pair, text, label, decisive):
    words = re.findall(r"[A-Za-z]+", text)
    matches = [i for i, word in enumerate(words) if word.lower() == decisive]
    assert len(matches) == 1
    rows.append({
        "id": f"C{len(rows) + 1:02d}", "family": family, "pair": pair, "text": text,
        "label": label, "gold_index": matches[0], "gold_word": decisive,
    })


def build():
    rows = []
    for i, (noun, adjective, polarity) in enumerate(NEGATION, 1):
        add(rows, "negation", f"N{i:02d}", f"The {noun} was {adjective}.", polarity, adjective)
        add(rows, "negation", f"N{i:02d}", f"The {noun} was not {adjective}.", 1 - polarity, "not")
    modifiers = [("very", "barely"), ("extremely", "hardly"), ("quite", "scarcely")]
    for i, (noun, adjective) in enumerate(DEGREE, 1):
        strong, weak = modifiers[(i - 1) % len(modifiers)]
        add(rows, "degree", f"D{i:02d}", f"The {noun} was {strong} {adjective}.", 1, strong)
        add(rows, "degree", f"D{i:02d}", f"The {noun} was {weak} {adjective}.", 0, weak)
    for i, (first, positive, second, negative) in enumerate(CONTRAST, 1):
        add(rows, "contrast", f"B{i:02d}", f"The {first} was {positive}, but the {second} was {negative}.", 0, negative)
        add(rows, "contrast", f"B{i:02d}", f"The {second} was {negative}, but the {first} was {positive}.", 1, positive)
    return rows


if __name__ == "__main__":
    path = ROOT / "data" / "controlled.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in build():
            print(json.dumps(row, ensure_ascii=False), file=stream)
