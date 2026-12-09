"""Draw the reproducible validation sample without redistributing its text."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import random
import re
from urllib.request import urlopen

import pyarrow.parquet as pq

REVISION = "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb"
URL = (
    f"https://huggingface.co/datasets/stanfordnlp/sst2/resolve/{REVISION}/"
    "data/validation-00000-of-00001.parquet"
)
WORD = re.compile(r"\b\w+(?:['’\-]\w+)*\b")


def sample(source):
    rows = pq.read_table(source, columns=["idx", "sentence", "label"]).to_pylist()
    rng = random.Random(20261209)
    chosen = []
    for label in (0, 1):
        eligible = [r for r in rows if r["label"] == label and 5 <= len(WORD.findall(r["sentence"])) <= 35]
        chosen.extend(rng.sample(sorted(eligible, key=lambda r: r["idx"]), 12))
    return [
        {"id": f"SST2-{r['idx']:04d}", "family": "sst2", "subset": "sst2",
         "text": r["sentence"].strip(), "label": r["label"]}
        for r in sorted(chosen, key=lambda record: record["idx"])
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--parquet", type=Path)
    args = parser.parse_args()
    if args.parquet:
        records = sample(args.parquet)
    else:
        with urlopen(URL, timeout=45) as response:
            records = sample(BytesIO(response.read()))
    with args.out.open("w", encoding="utf-8", newline="\n") as destination:
        for record in records:
            print(json.dumps(record, ensure_ascii=False), file=destination)
