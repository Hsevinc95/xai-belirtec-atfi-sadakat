"""Token attribution, erasure faithfulness and attention-head intervention."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import csv
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
from scipy.stats import kendalltau
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
CONTROL_SHA = "aaa9a3feb3013ab81575b6b77326e9186aee6b2218f06fcfa94433f76896adcc"
SEED = 20261209
METHODS = ("Attention", "Rollout", "IG", "LOO")
FILLS = ("delete", "mask")
RANDOM_REPEATS = 12
WORD = re.compile(r"\b\w+(?:['’\-]\w+)*\b")


def load_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tau(a, b):
    return float(kendalltau(a, b, variant="b").statistic)


def rank(values, tie):
    return np.lexsort((tie, -np.asarray(values))).tolist()


def moments(values):
    valid = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    return {
        "mean": float(valid.mean()) if len(valid) else None,
        "sd": float(valid.std(ddof=1)) if len(valid) > 1 else None,
        "n": int(len(valid)),
    }


def summarize(rows, group, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in group)].append(row)
    return [
        {**dict(zip(group, values)), **{m: moments(r[m] for r in records) for m in metrics}}
        for values, records in groups.items()
    ]


@dataclass
class Sentence:
    text: str
    words: list

    @classmethod
    def of(cls, text):
        return cls(text, list(WORD.finditer(text)))

    def replace(self, selected, fill, mask_text):
        if not selected:
            return self.text
        chunks = []
        tail = 0
        for index, word in enumerate(self.words):
            chunks.append(self.text[tail:word.start()])
            value = word.group()
            if index in selected:
                value = "" if fill == "delete" else mask_text
            chunks.append(value)
            tail = word.end()
        chunks.append(self.text[tail:])
        changed = " ".join("".join(chunks).split())
        return re.sub(r"\s+([.,!?;:])", r"\1", changed)

    def groups(self, offsets):
        groups = [
            [j for j, (start, end) in enumerate(offsets)
             if end > start and start < word.end() and end > word.start()]
            for word in self.words
        ]
        assert all(groups)
        assert len({j for group in groups for j in group}) == sum(map(len, groups))
        return groups


class Engine:
    def __init__(self, local, revision, threads):
        torch.set_num_threads(threads)
        torch.manual_seed(SEED)
        source = str(local) if local else MODEL
        options = {"local_files_only": True} if local else {"revision": revision}
        self.tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, **options)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            source, attn_implementation="eager", use_safetensors=True, **options
        ).eval().requires_grad_(False)
        self.embedding = self.model.get_input_embeddings()
        self.layers = self.model.distilbert.transformer.layer
        assert len(self.layers) == 6 and self.model.config.n_heads == 12
        assert self.model.config.id2label == {0: "NEGATIVE", 1: "POSITIVE"}

    @torch.no_grad()
    def predictions(self, texts, batch=32):
        outputs = []
        for index in range(0, len(texts), batch):
            inputs = self.tokenizer(texts[index:index + batch], padding=True, return_tensors="pt")
            logits = self.model(**inputs).logits
            outputs.append(logits.softmax(-1).numpy())
        return np.concatenate(outputs)

    def ig(self, ids, attention, lexical, target, n):
        baseline = ids.clone()
        baseline[0, lexical] = self.tokenizer.mask_token_id
        start, end = self.embedding(baseline).detach(), self.embedding(ids).detach()
        delta = end - start
        points, weights = np.polynomial.legendre.leggauss(n)
        points = torch.tensor((points + 1) / 2, dtype=start.dtype)
        weights = torch.tensor(weights / 2, dtype=start.dtype)

        def margin(logits):
            return logits[:, target] - logits[:, 1 - target]

        total = torch.zeros_like(delta[0])
        for t, w in zip(points.split(12), weights.split(12)):
            path = (start + t[:, None, None] * delta).detach().requires_grad_(True)
            result = margin(self.model(
                inputs_embeds=path, attention_mask=attention.expand(len(t), -1)
            ).logits)
            grad, = torch.autograd.grad(result.sum(), path)
            total += (grad * w[:, None, None]).sum(dim=0)
        values = (delta[0] * total).sum(dim=-1).numpy()
        with torch.no_grad():
            logits_pair = self.model(
                inputs_embeds=torch.cat([start, end]),
                attention_mask=attention.expand(2, -1),
            ).logits
            expected = float(torch.diff(margin(logits_pair))[0])
        return values, expected, abs(float(values.sum()) - expected)

    def attributions(self, sent):
        inputs = self.tokenizer(sent.text, return_tensors="pt", return_offsets_mapping=True)
        offsets = inputs.pop("offset_mapping")[0].tolist()
        groups = sent.groups(offsets)
        with torch.no_grad():
            output = self.model(**inputs, output_attentions=True)
        prob = output.logits.softmax(dim=-1)[0].numpy()
        target = int(np.argmax(prob))
        weights = [layer[0].mean(dim=0).numpy() for layer in output.attentions]
        identity = np.eye(len(offsets))
        flow = identity.copy()
        for layer in weights:
            np.testing.assert_allclose(layer.sum(axis=-1), 1, atol=1e-5)
            layer = layer + identity
            flow = (layer / layer.sum(axis=-1, keepdims=True)) @ flow
        np.testing.assert_allclose(flow.sum(axis=-1), 1, atol=1e-5)
        ig_steps = 48
        lexical = [index for group in groups for index in group]
        ig, total, error = self.ig(inputs.input_ids, inputs.attention_mask, lexical, target, ig_steps)
        if error > 0.025:
            ig_steps = 112
            ig, total, error = self.ig(inputs.input_ids, inputs.attention_mask, lexical, target, ig_steps)
        raw = {"Attention": weights[-1][0], "Rollout": flow[0], "IG": ig}
        scores = {
            method: np.array([abs(float(values[group].sum())) for group in groups])
            for method, values in raw.items()
        }
        return prob, target, groups, scores, ig, total, error, ig_steps

    def head_ablation(self, texts, originals, targets):
        def no_op(_, args):
            return args

        def zero_head(head):
            def run(_, args):
                context = args[0].clone()
                width = context.shape[-1] // self.model.config.n_heads
                context[..., head * width:(head + 1) * width] = 0
                return (context, *args[1:])
            return run

        ordinary = self.predictions(texts)
        np.testing.assert_allclose(ordinary[np.arange(len(texts)), targets], originals, atol=3e-6)
        handle = self.layers[0].attention.out_lin.register_forward_pre_hook(no_op)
        try:
            control = self.predictions(texts)
        finally:
            handle.remove()
        np.testing.assert_array_equal(control, ordinary)
        rows = []
        for layer_index, layer in enumerate(self.layers):
            for head in range(self.model.config.n_heads):
                handle = layer.attention.out_lin.register_forward_pre_hook(zero_head(head))
                try:
                    changed = self.predictions(texts)
                finally:
                    handle.remove()
                for i, (initial, target) in enumerate(zip(originals, targets)):
                    after = float(changed[i, target])
                    rows.append({
                        "case": i, "layer": layer_index + 1, "head": head + 1,
                        "before": initial, "after": after, "delta": after - initial,
                        "absolute": abs(after - initial),
                        "flip": int(int(np.argmax(changed[i])) != target),
                    })
        np.testing.assert_array_equal(self.predictions(texts), ordinary)
        return rows, float(np.abs(control - ordinary).max())


def measure_case(engine, record, rng):
    sent = Sentence.of(record["text"])
    n = len(sent.words)
    prob, target, groups, scores, ig, margin, error, points = engine.attributions(sent)
    original = float(prob[target])
    mask = engine.tokenizer.mask_token
    universe = set(range(n))
    tie = rng.permutation(n)

    # Same perturbed strings are evaluated only once per sentence.
    lookup = {sent.text: original}

    def fill_lookup(keys):
        missing = list(dict.fromkeys(value for value in keys if value not in lookup))
        if missing:
            values = engine.predictions(missing)
            lookup.update(zip(missing, [float(p[target]) for p in values]))

    singles = {
        fill: [sent.replace({j}, fill, mask) for j in range(n)]
        for fill in FILLS
    }
    fill_lookup(x for group in singles.values() for x in group)
    effects = {fill: np.array([original - lookup[x] for x in values]) for fill, values in singles.items()}
    scores["LOO"] = np.abs(effects["delete"])
    orders = {m: [rank(v, tie)] for m, v in scores.items()}
    orders["Random"] = [rng.permutation(n).tolist() for _ in range(RANDOM_REPEATS)]

    def case_fields():
        return {"id": record["id"], "family": record["family"], "subset": record["subset"]}

    model_rows, gold_rows, work = [], [], []
    for method, rankings in orders.items():
        for rep, order in enumerate(rankings):
            if "gold_index" in record:
                gold_rank = order.index(record["gold_index"]) + 1
                gold_rows.append({
                    **case_fields(), "method": method, "rep": rep,
                    "hit1": int(gold_rank == 1), "hit3": int(gold_rank <= 3), "mrr": 1 / gold_rank,
                })
            for fill in FILLS:
                effect_rank = rank(np.abs(effects[fill]), tie)
                # A random ordering's score at index i is minus its position.
                metric_values = scores[method] if method in scores else -np.argsort(order)
                model_rows.append({
                    **case_fields(), "method": method, "rep": rep, "fill": fill,
                    "tau": tau(metric_values, np.abs(effects[fill])),
                    "hit1": int(order[0] == effect_rank[0]),
                })
                for k in (1, 2, 3):
                    top = set(order[:k])
                    removed = sent.replace(top, fill, mask)
                    kept = sent.replace(universe - top, fill, mask)
                    work.append((method, rep, fill, k, removed, kept))
    fill_lookup(text for row in work for text in row[-2:])
    eraser = [
        {**case_fields(), "method": method, "rep": rep, "fill": fill, "k": k,
         "comprehensiveness": original - lookup[removed], "sufficiency": original - lookup[kept]}
        for method, rep, fill, k, removed, kept in work
    ]
    words = [
        {
            **case_fields(), "index": j, "word": word.group(), "pieces": len(groups[j]),
            "attention": scores["Attention"][j], "rollout": scores["Rollout"][j],
            "ig_signed": float(ig[groups[j]].sum()), "ig_abs": scores["IG"][j],
            "delete_delta": effects["delete"][j], "mask_delta": effects["mask"][j],
            "gold": int(j == record.get("gold_index", -1)),
        }
        for j, word in enumerate(sent.words)
    ]
    prediction = {
        **case_fields(), "pair": record.get("pair", ""), "text": record["text"],
        "gold_word": record.get("gold_word", ""), "label": record["label"], "target": target,
        "positive": float(prob[1]), "target_p": original, "correct": int(target == record["label"]),
        "ig_points": points, "ig_margin_delta": margin, "ig_abs_residual": error,
        "word_count": n, "multiwordpiece_words": sum(len(indices) > 1 for indices in groups),
    }
    return prediction, words, gold_rows, model_rows, eraser


def average_repeats(rows, dimensions, metrics):
    return [
        {**{k: row[k] for k in dimensions}, **{m: row[m]["mean"] if row[m]["n"] else float("nan") for m in metrics}}
        for row in summarize(rows, dimensions, metrics)
    ]


def fill_order_report(eraser_summary):
    results = []
    for subset in sorted({row["subset"] for row in eraser_summary}):
        for k in (1, 2, 3):
            for metric in ("comprehensiveness", "sufficiency"):
                values = {}
                for fill in FILLS:
                    values[fill] = [
                        next(row[metric]["mean"] for row in eraser_summary if
                             (row["subset"], row["fill"], row["k"], row["method"]) == (subset, fill, k, method))
                        for method in METHODS
                    ]
                sign = 1 if metric == "comprehensiveness" else -1
                order = {fill: [METHODS[i] for i in rank(sign * np.array(values[fill]), np.arange(len(METHODS)))]
                         for fill in FILLS}
                results.append({"subset": subset, "k": k, "metric": metric,
                                **order, "tau": tau(values["delete"], values["mask"])})
    return results


def run(args):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    controlled_path = ROOT / "data" / "controlled.jsonl"
    assert hashlib.sha256(controlled_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == CONTROL_SHA
    controlled = [dict(row, subset="controlled") for row in load_rows(controlled_path)]
    assert len(controlled) == 72
    for row in controlled:
        sent = Sentence.of(row["text"])
        assert sent.words[row["gold_index"]].group().lower() == row["gold_word"]
    real = load_rows(args.real_data) if args.real_data is not None else []
    records = controlled + real
    engine = Engine(args.model_dir, args.revision, args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    predictions, all_words, gold, model, eraser = [], [], [], [], []
    for i, record in enumerate(records, 1):
        pred, words, gold_rows, model_rows, eraser_rows = measure_case(engine, record, rng)
        if record["subset"] == "controlled":
            all_words.extend(words)
        else:
            pred["text"] = ""
        predictions.append(pred)
        gold.extend(gold_rows)
        model.extend(model_rows)
        eraser.extend(eraser_rows)
        if i % 8 == 0 or i == len(records):
            print(f"Attribution and ERASER: {i}/{len(records)}", flush=True)
    for name, values in (
        ("predictions", predictions), ("word_scores", all_words), ("gold_metrics", gold),
        ("model_metrics", model), ("eraser", eraser),
    ):
        save_csv(args.out / f"{name}.csv", values)
    controlled_preds = predictions[:len(controlled)]
    print("Ablating 72 heads", flush=True)
    heads, no_op_change = engine.head_ablation(
        [row["text"] for row in controlled_preds], [row["target_p"] for row in controlled_preds],
        [row["target"] for row in controlled_preds],
    )
    for row in heads:
        row["id"] = controlled[row["case"]]["id"]
    save_csv(args.out / "head_ablation.csv", heads)

    pair_rows = []
    for pair in dict.fromkeys(row["pair"] for row in controlled_preds):
        left, right = [record for record in controlled_preds if record["pair"] == pair]
        pos = left if left["label"] == 1 else right
        neg = right if left["label"] == 1 else left
        pair_rows.append({
            "pair": pair, "family": left["family"], "both_correct": left["correct"] * right["correct"],
            "correct_direction": int(pos["positive"] > neg["positive"]),
            "positive_gap": pos["positive"] - neg["positive"],
        })
    save_csv(args.out / "pairs.csv", pair_rows)
    gold_case = average_repeats(gold, ["id", "family", "method"], ["hit1", "hit3", "mrr"])
    mod_case = average_repeats(model, ["id", "subset", "family", "method", "fill"], ["tau", "hit1"])
    era_case = average_repeats(
        eraser, ["id", "subset", "family", "method", "fill", "k"],
        ["comprehensiveness", "sufficiency"],
    )
    era_summary = summarize(era_case, ["subset", "method", "fill", "k"], ["comprehensiveness", "sufficiency"])
    summary = {
        "metadata": {
            "model": MODEL, "revision": args.revision, "seed": SEED, "controlled_sha256": CONTROL_SHA,
            "control_n": len(controlled), "real_n": len(real), "random_repeats": RANDOM_REPEATS,
            "torch": torch.__version__, "no_op_head_control": no_op_change,
        },
        "prediction": summarize(predictions, ["subset"], ["correct", "ig_abs_residual", "word_count"]),
        "family": summarize(controlled_preds, ["family"], ["correct"]),
        "pairs": summarize(pair_rows, ["family"], ["both_correct", "correct_direction", "positive_gap"]),
        "gold": summarize(gold_case, ["method"], ["hit1", "hit3", "mrr"]),
        "gold_family": summarize(gold_case, ["family", "method"], ["hit1", "hit3", "mrr"]),
        "model_effect": summarize(mod_case, ["subset", "method", "fill"], ["tau", "hit1"]),
        "eraser": era_summary,
        "fill_orders": fill_order_report(era_summary),
        "heads": summarize(heads, ["layer", "head"], ["absolute", "delta", "flip"]),
        "head_layers": summarize(heads, ["layer"], ["absolute", "delta", "flip"]),
        "head_total": summarize(heads, [], ["absolute", "delta", "flip"])[0],
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=(ROOT / "MODEL_REVISION").read_text(encoding="ascii").strip())
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--real-data", type=Path, help="Optional local JSONL evaluation sample")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())
