"""Merge bench/results.jsonl (speed) and bench/judge_scores.jsonl (quality) into one table.

    python bench_report.py [--bench_dir bench]
"""
import json
import os


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as fp:
        return [json.loads(line) for line in fp if line.strip()]


def main(bench_dir='bench'):
    speed = {r['output']: r for r in read_jsonl(f'{bench_dir}/results.jsonl')}
    judge = {r['output']: r for r in read_jsonl(f'{bench_dir}/judge_scores.jsonl')}
    header = ('model', 'config', 'ok', 's/sent', 'tok/sent', 'judge_all', 'judge_hq', 'steps (s)')
    rows = []
    if '__sys3__' in judge:
        j = judge['__sys3__']
        rows.append(('original sys3', '(human 2.341 / hq 2.259)', '', '', '', j['judge_rank_all'], j['judge_rank_hq'], ''))
    for out, r in speed.items():
        j = judge.get(out, {})
        rows.append((r['model'], r['config'], f"{r['n_ok']}/{r['n_in']}", r['s_per_sentence'],
                     r['gen_tokens_per_sentence'], j.get('judge_rank_all', ''), j.get('judge_rank_hq', ''),
                     ' '.join(f'{k}={v}' for k, v in r['step_s'].items())))
    print('| ' + ' | '.join(header) + ' |')
    print('|' + '---|' * len(header))
    for row in rows:
        print('| ' + ' | '.join(str(x) for x in row) + ' |')


if __name__ == '__main__':
    from fire import Fire
    Fire(main)
