"""Iterate on the seeded pipeline without reloading the LLM.

Loads gpt-oss-120b once, then polls <queue>/*.json for jobs. Each job reloads
llm_text2picto_review_visual_sequential_seeded (so prompt edits are picked up),
runs the requested configurations on the eval set and scores them with the LLM
judge (judge_ranking.py). One JSON line per run goes to bench/dev_results.jsonl.

Job file: {"tag": "v1", "configs": ["llm-merged"], "score": ["bench/x.parquet"]}
    configs: pipeline configurations to run (draft-review), output bench/dev/<tag>__<config>.parquet
    score:   existing output files to judge only

    python dev_server.py            # then drop job files into bench/queue/
"""
import glob
import importlib
import json
import logging
import os
import sys
import time
import traceback

from datasets import Dataset

import llm_backend
from matcher import Matcher
from llmtext2picto.utils import read_json
import judge_ranking
from eval_ranking import load_ranking, systems, read_outputs
import llm_text2picto_review_visual_sequential_seeded as seeded


def judge_file(judge, data, path):
    outs = read_outputs(path)
    items = [(e['sentence'], [systems(e)[1][0], systems(e)[2][0], outs.get(e['sentence'], []), systems(e)[4][0]])
             for e in data]
    ranks = judge.rank(items)
    return {'missing': sum(e['sentence'] not in outs for e in data), **judge_ranking.summarize(ranks, data, 2)}, ranks[:, 2]


def main(queue='bench/queue', out_dir='bench/dev', dataset_path='eval_all.json',
         ranking_path='../../ranking_with_scores.json', descriptions_path='../../descriptions_cleaned.json',
         reasoning='low'):
    os.makedirs(queue, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    logger = logging.getLogger('dev')
    logger.addHandler(logging.StreamHandler(sys.stderr))
    logger.setLevel(logging.WARNING)

    llm = llm_backend.Backend.for_name('vllm', 'openai/gpt-oss-120b', max_length=16384,
                                       reasoning_parser='gpt-oss', gpu_memory_utilization=0.85)
    matcher = Matcher('matcher.pt', device='cuda')
    judge = judge_ranking.Judge(llm=llm, descriptions_path=descriptions_path)
    data = load_ranking(ranking_path)
    print('READY', flush=True)

    while True:
        jobs = sorted(glob.glob(f'{queue}/*.json'))
        if not jobs:
            time.sleep(5)
            continue
        job_path = jobs[0]
        job = json.load(open(job_path))
        os.rename(job_path, job_path + '.running')
        try:
            importlib.reload(seeded)
            descriptions = seeded.read_descriptions(descriptions_path)
            instances = [x for x in read_json(dataset_path) if x.get('picto')]
            files = list(job.get('score', []))
            timings = {}
            for config in job.get('configs', []):
                draft, review = config.split('-')
                pipeline = seeded.Pipeline(llm, matcher, descriptions, logger, draft=draft, review=review,
                                           reasoning=job.get('reasoning', reasoning),
                                           **job.get('pipeline_kwargs', {}))
                t0 = time.perf_counter()
                results = pipeline.run(instances, [f'{dataset_path}:{i}' for i in range(len(instances))])
                out_path = f"{out_dir}/{job['tag']}__{config}.parquet"
                Dataset.from_list(results).to_parquet(out_path)
                timings[out_path] = {'s_per_sentence': round((time.perf_counter() - t0) / len(instances), 3),
                                     'n_ok': len(results)}
                files.append(out_path)
            for path in (files if job.get('judge', True) else []):
                record, ranks = judge_file(judge, data, path)
                record = {'tag': job['tag'], 'output': path, **timings.get(path, {}), **record}
                print(json.dumps(record), flush=True)
                with open('bench/dev_results.jsonl', 'a') as fp:
                    fp.write(json.dumps(record) + '\n')
                with open(path.replace('.parquet', '.ranks.json'), 'w') as fp:
                    json.dump([None if r != r else float(r) for r in ranks], fp)
            os.rename(job_path + '.running', job_path + '.done')
        except Exception:
            traceback.print_exc()
            os.rename(job_path + '.running', job_path + '.failed')


if __name__ == '__main__':
    from fire import Fire
    Fire(main)
