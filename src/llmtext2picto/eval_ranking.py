"""Automatic proxy of the human ranking stored in ranking_with_scores.json.

Each entry of the ranking file holds one French sentence and four pictogram
translations (system 1 = human, 2 = input proposal of the seeded pipeline,
3 = llm_text2picto_review_visual_sequential_seeded.py, 4 = model trained on 3)
with their mean human rank `score_moyen` (1 = best, 4 = worst).

A new system cannot be ranked by humans on the fly, so we estimate its mean
rank from its similarity to the four ranked translations:

    pred_rank = sum_i w_i * score_i,   w_i = softmax(F1(out, sys_i) / tau)

where F1 is the bag-of-pictograms F1 between the two sequences. An output
identical to one ranked translation gets (almost) that translation's score.
The proxy is validated by leave-one-out over the four existing systems
(`python eval_ranking.py validate`).

Commands:
    python eval_ranking.py make_input ranking_with_scores.json eval_all.json [--min_kendall 0.5]
    python eval_ranking.py validate ranking_with_scores.json
    python eval_ranking.py score ranking_with_scores.json output.parquet [--min_kendall 0.5]
"""
import json
import math
from collections import Counter

import numpy as np


def f1(a, b):
    a, b = Counter(map(str, a)), Counter(map(str, b))
    if not a or not b:
        return 0.0
    common = sum((a & b).values())
    if common == 0:
        return 0.0
    p, r = common / sum(a.values()), common / sum(b.values())
    return 2 * p * r / (p + r)


def load_ranking(path, min_kendall=0.0):
    with open(path, encoding='utf-8') as fp:
        data = json.load(fp)
    return [e for e in data if e['kendall_w'] >= min_kendall]


def systems(entry):
    return {t['system_id']: ([str(x) for x in t['picto_translation']], t['score_moyen'])
            for t in entry['translations']}


def predict_rank(output, refs, tau=0.1):
    """refs: list of (pictos, score)."""
    sims = np.array([f1(output, p) for p, _ in refs])
    scores = np.array([s for _, s in refs])
    w = np.exp((sims - sims.max()) / tau)
    w /= w.sum()
    return float((w * scores).sum()), sims


def make_input(ranking_path, output_path, min_kendall=0.0, seed_system=2):
    """Build the pipeline input: text = sentence, picto = translation of `seed_system`."""
    out = []
    for e in load_ranking(ranking_path, min_kendall):
        s = systems(e)
        out.append({'text': e['sentence'], 'picto': s[seed_system][0],
                    'origin': e['origin'], 'kendall_w': e['kendall_w']})
    with open(output_path, 'w', encoding='utf-8') as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print(f'wrote {len(out)} instances to {output_path}')


def validate(ranking_path, min_kendall=0.0, tau=0.1):
    """Leave-one-out: predict each existing system's score from the 3 others."""
    data = load_ranking(ranking_path, min_kendall)
    true_by_sys, pred_by_sys = {}, {}
    per_sentence = []
    for e in data:
        s = systems(e)
        for sid, (pictos, score) in s.items():
            refs = [v for k, v in s.items() if k != sid]
            pred, _ = predict_rank(pictos, refs, tau)
            true_by_sys.setdefault(sid, []).append(score)
            pred_by_sys.setdefault(sid, []).append(pred)
            per_sentence.append((score, pred))
    t, p = np.array(per_sentence).T
    print(f'n={len(data)} tau={tau}  per-item pearson={np.corrcoef(t, p)[0, 1]:.3f}')
    for sid in sorted(true_by_sys):
        print(f'  sys {sid}: true mean rank {np.mean(true_by_sys[sid]):.3f}  '
              f'LOO predicted {np.mean(pred_by_sys[sid]):.3f}')


def read_outputs(path, result_column='pictos', text_column='text'):
    if path.endswith('.parquet'):
        from datasets import Dataset
        rows = list(Dataset.from_parquet(path))
    else:
        with open(path, encoding='utf-8') as fp:
            rows = json.load(fp)
    return {r[text_column]: [str(x) for x in r[result_column]] for r in rows}


def score_outputs(outputs, ranking_path, min_kendall=0.0, tau=0.1):
    """outputs: {sentence: [picto_id, ...]}. Returns a metrics dict."""
    data = load_ranking(ranking_path, min_kendall)
    preds, f1_human, f1_best, f1_seed, lengths, missing = [], [], [], [], [], 0
    for e in data:
        out = outputs.get(e['sentence'])
        if out is None:
            missing += 1
            continue
        s = systems(e)
        pred, _ = predict_rank(out, list(s.values()), tau)
        preds.append(pred)
        f1_human.append(f1(out, s[1][0]))
        best = min(s.values(), key=lambda v: v[1])[0]
        f1_best.append(f1(out, best))
        f1_seed.append(f1(out, s[2][0]))
        lengths.append(len(out))
    return {
        'n': len(preds), 'missing': missing,
        'pred_rank': float(np.mean(preds)) if preds else math.nan,
        'f1_human': float(np.mean(f1_human)) if preds else math.nan,
        'f1_best': float(np.mean(f1_best)) if preds else math.nan,
        'f1_seed': float(np.mean(f1_seed)) if preds else math.nan,
        'avg_len': float(np.mean(lengths)) if preds else math.nan,
    }


def reference_table(ranking_path, min_kendall=0.0, tau=0.1):
    """Score the four existing systems with the same proxy (in-sample)."""
    data = load_ranking(ranking_path, min_kendall)
    rows = {}
    for sid in (1, 2, 3, 4):
        outputs = {e['sentence']: systems(e)[sid][0] for e in data}
        m = score_outputs(outputs, ranking_path, min_kendall, tau)
        m['true_rank'] = float(np.mean([systems(e)[sid][1] for e in data]))
        rows[f'sys{sid}'] = m
    return rows


def score(ranking_path, output_path, min_kendall=0.0, tau=0.1):
    print(json.dumps(score_outputs(read_outputs(output_path), ranking_path, min_kendall, tau), indent=1))


if __name__ == '__main__':
    from fire import Fire
    Fire({'make_input': make_input, 'validate': validate, 'score': score,
          'reference': lambda ranking_path, min_kendall=0.0: print(json.dumps(reference_table(ranking_path, min_kendall), indent=1))})
