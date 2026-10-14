"""Paired comparison of two judged outputs (per-sentence judge ranks from dev_server.py).

    python compare_runs.py bench/dev/v1__seed-merged bench/gpt-oss-120b__seed-merged [--show 15]
"""
import json

import numpy as np
from datasets import Dataset

from eval_ranking import load_ranking
from matcher import Matcher


def load(prefix):
    ranks = np.array(json.load(open(prefix + '.ranks.json')), dtype=float)
    rows = {r['text']: r['pictos'] for r in Dataset.from_parquet(prefix + '.parquet')} \
        if not prefix.endswith('sys3') else {r['text']: r['pictos'] for r in json.load(open(prefix + '.json'))}
    return ranks, rows


def main(a, b, show=15, ranking_path='../../ranking_with_scores.json'):
    data = load_ranking(ranking_path)
    (ra, oa), (rb, ob) = load(a), load(b)
    d = ra - rb
    ok = ~np.isnan(d)
    rng = np.random.default_rng(0)
    boot = [rng.choice(d[ok], ok.sum()).mean() for _ in range(2000)]
    print(f'A={ra[ok].mean():.3f} B={rb[ok].mean():.3f} diff(A-B)={d[ok].mean():+.3f} '
          f'95%CI=[{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}] '
          f'A better on {(d < 0).sum()}, worse on {(d > 0).sum()}')
    if show:
        m = Matcher('matcher.pt', device='cpu')
        lem = lambda ids: ' '.join(p['lemma'].replace(' ', '_') for p in m.lookup(ids))
        for i in np.argsort(-np.abs(np.nan_to_num(d)))[:show]:
            t = data[i]['sentence']
            print(f'{d[i]:+.1f} {t}\n    A {lem(oa.get(t, []))}\n    B {lem(ob.get(t, []))}')


if __name__ == '__main__':
    from fire import Fire
    Fire(main)
