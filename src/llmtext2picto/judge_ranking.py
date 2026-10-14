"""LLM judge reproducing the human ranking protocol of ranking_with_scores.json.

Humans ranked, for each sentence, four translations (1 = human, 2 = seed input,
3 = seeded pipeline, 4 = trained model). Reference-based metrics (F1 against the
human translation) do not correlate with these ranks (r = -0.07), so a new
system X is evaluated the way system 3 was: the judge ranks {1, 2, 4, X} and X's
mean rank is directly comparable to system 3's human mean rank (2.34 on the
121 sentences, 2.26 on the kendall_w >= 0.5 subset).

Each pictogram is shown as `lemma [what the pictogram shows]`; every list is
judged under two shuffles (position-bias control) and the ranks are averaged.

    python judge_ranking.py calibrate            # judge {1,2,3,4}, compare with humans
    python judge_ranking.py score bench/*.parquet
"""
import glob
import hashlib
import json
import os
import random
import re
import sys

import numpy as np
from scipy.stats import spearmanr

import llm_backend
from matcher import Matcher
from llm_text2picto_review_visual_sequential_seeded import read_descriptions
from eval_ranking import load_ranking, systems, read_outputs

LETTERS = 'ABCD'
SCHEMA = {
    "type": "object",
    "properties": {"ranking": {"type": "array", "items": {"type": "string", "enum": list(LETTERS)},
                               "minItems": 4, "maxItems": 4}},
    "required": ["ranking"],
}

PROMPT = '''You evaluate pictogram translations of a French sentence, made for Augmentative and
Alternative Communication (AAC). The reader cannot read text: they only see the pictograms, in
order. Each pictogram is given as `lemma [what the pictogram shows]`.

Rank the four translations from best to worst by how well a reader looking at the pictograms
would recover the exact meaning of the sentence:
1. Adequacy first: every concept needed to understand the sentence is present, with the right
   sense (judge by what the pictogram shows), and the relations, negation, tense and question
   are rendered. A missing or misleading key concept is the worst error.
2. Then clarity: pictograms that are concrete and unambiguous beat abstract or vague ones.
3. Then conciseness: no superfluous, redundant or unrelated pictograms.
No ties: output a strict ranking of the four letters, best first.

Sentence: {sentence}

{translations}

Output JSON: {{"ranking": ["<best>", "...", "...", "<worst>"]}}'''


class Judge:
    def __init__(self, model='openai/gpt-oss-120b', parser='gpt-oss', reasoning='medium',
                 matcher_model='matcher.pt', descriptions_path='../../descriptions_cleaned.json', n_perm=2,
                 llm=None):
        # llm: an already loaded backend (e.g. shared with the pipeline in dev_server.py)
        self.llm = llm or llm_backend.Backend.for_name('vllm', model, max_length=16384, reasoning_parser=parser,
                                                       gpu_memory_utilization=0.9)
        self.reasoning, self.n_perm = reasoning, n_perm
        self.matcher = Matcher(matcher_model, device='cpu')
        self.descriptions = read_descriptions(descriptions_path)

    def gloss(self, pictos):
        items = []
        for p in self.matcher.lookup(pictos):
            desc = self.descriptions.get(p['picto_id'], p['definition'])
            items.append(f"{p['lemma']} [{desc.rstrip('.')}]")
        return ' | '.join(items) if items else '(empty)'

    def rank(self, items):
        """items: list of (sentence, [seq0, seq1, seq2, seq3]) -> array (n, 4) of mean ranks (1..4)."""
        prompts, meta = [], []
        for idx, (sentence, seqs) in enumerate(items):
            for perm_id in range(self.n_perm):
                rnd = random.Random(int(hashlib.md5(f'{sentence}{perm_id}'.encode()).hexdigest(), 16))
                order = list(range(4))
                rnd.shuffle(order)
                text = '\n'.join(f'Translation {LETTERS[pos]}: {self.gloss(seqs[k])}' for pos, k in enumerate(order))
                prompts.append([{'role': 'user', 'content': PROMPT.format(sentence=sentence, translations=text)}])
                meta.append((idx, order))
        outputs = self.llm.inference_batch(prompts, SCHEMA, max_new_tokens=4096, reasoning=self.reasoning, temperature=0.0)
        ranks = np.zeros((len(items), 4))
        counts = np.zeros(len(items))
        for (idx, order), (_, response) in zip(meta, outputs):
            try:
                ranking = json.loads(response)['ranking']
                assert sorted(ranking) == list(LETTERS)
            except Exception:
                continue
            for r, letter in enumerate(ranking):
                ranks[idx, order[LETTERS.index(letter)]] += r + 1
            counts[idx] += 1
        ok = counts > 0
        ranks[ok] /= counts[ok][:, None]
        ranks[~ok] = np.nan
        return ranks


def summarize(ranks, data, col, min_kendall=0.5):
    hq = np.array([e['kendall_w'] >= min_kendall for e in data])
    return {'judge_rank_all': round(float(np.nanmean(ranks[:, col])), 3),
            'judge_rank_hq': round(float(np.nanmean(ranks[hq, col])), 3),
            'n_judged': int((~np.isnan(ranks[:, col])).sum())}


def calibrate(ranking_path='../../ranking_with_scores.json', out='bench/judge_calibration.json', judge=None, **kw):
    own = judge is None
    judge = judge or Judge(**kw)
    data = load_ranking(ranking_path)
    items = [(e['sentence'], [systems(e)[k][0] for k in (1, 2, 3, 4)]) for e in data]
    ranks = judge.rank(items)
    human = np.array([[systems(e)[k][1] for k in (1, 2, 3, 4)] for e in data])
    rho = [spearmanr(j, h).correlation for j, h in zip(ranks, human) if not np.isnan(j).any()]
    report = {'per_sentence_spearman': round(float(np.nanmean(rho)), 3),
              'pooled_pearson': round(float(np.corrcoef(ranks[~np.isnan(ranks)], human[~np.isnan(ranks)])[0, 1]), 3)}
    for col, k in enumerate((1, 2, 3, 4)):
        report[f'sys{k}'] = {'human_all': round(float(human[:, col].mean()), 3), **summarize(ranks, data, col)}
    print(json.dumps(report, indent=1))
    json.dump(report, open(out, 'w'), indent=1)
    if own:
        judge.llm.cleanup()


def score(*outputs, ranking_path='../../ranking_with_scores.json', out='bench/judge_scores.jsonl',
          do_calibrate=False, **kw):
    """Judge every output file as system X in {1, 2, 4, X}; X in column 2 (system 3's slot).
    --do_calibrate runs calibrate() first with the same loaded judge."""
    files = sorted({f for pattern in outputs for f in glob.glob(pattern)})
    judge = Judge(**kw)
    if do_calibrate:
        calibrate(ranking_path, judge=judge)
    data = load_ranking(ranking_path)
    # reference: the original system 3 judged in the same setting
    files = ['__sys3__'] + files
    for path in files:
        if path == '__sys3__':
            outs = {e['sentence']: systems(e)[3][0] for e in data}
        else:
            outs = read_outputs(path)
        # missing outputs (pipeline failure) are judged as an empty sequence
        items = [(e['sentence'], [systems(e)[1][0], systems(e)[2][0], outs.get(e['sentence'], []), systems(e)[4][0]])
                 for e in data]
        ranks = judge.rank(items)
        record = {'output': path, 'missing': sum(e['sentence'] not in outs for e in data), **summarize(ranks, data, 2)}
        print(json.dumps(record), flush=True)
        with open(out, 'a') as fp:
            fp.write(json.dumps(record) + '\n')
    judge.llm.cleanup()


if __name__ == '__main__':
    from fire import Fire
    Fire({'calibrate': calibrate, 'score': score})
