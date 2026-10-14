"""Benchmark LLMs x pipeline configurations on the human-ranked sentences.

Loads one model, runs every requested (draft, review) configuration of
llm_text2picto_review_visual_sequential_seeded.Pipeline on the eval set, and
appends one JSON line per configuration (timings, generated tokens, success
rate) to <out_dir>/results.jsonl. Outputs go to <out_dir>/<model>__<draft>-<review>.parquet
and are scored afterwards with judge_ranking.py.

    python eval_ranking.py make_input ../../ranking_with_scores.json eval_all.json
    python bench_models.py gpt-oss-120b --configs seed-sequential,seed-merged,llm-none,llm-merged
"""
import json
import logging
import os
import sys
import time

from datasets import Dataset

import llm_backend
from matcher import Matcher
from llmtext2picto.utils import read_json
from llm_text2picto_review_visual_sequential_seeded import Pipeline, read_descriptions

MODELS_DIR = os.path.expanduser('~/panta_evaluation/models')
MODELS = {
    # name: (path or hub id, reasoning_parser, reasoning)
    'gpt-oss-120b': ('openai/gpt-oss-120b', 'gpt-oss', 'low'),
    'gpt-oss-120b-medium': ('openai/gpt-oss-120b', 'gpt-oss', 'medium'),
    'gpt-oss-20b': ('openai/gpt-oss-20b', 'gpt-oss', 'low'),
    'qwen3-32b': ('Qwen/Qwen3-32B', 'think', 'low'),
    'qwen3-32b-nothink': ('Qwen/Qwen3-32B', 'nothink', 'no'),
    'deepseek-r1-32b': (f'{MODELS_DIR}/DeepSeek-R1-Distill-Qwen-32B', 'think', 'low'),
    'mistral-small-24b': (f'{MODELS_DIR}/Mistral-Small-3.2-24B-Instruct-2506', 'nothink', 'no'),
}


def main(model_name, configs='seed-sequential,seed-merged,llm-none,llm-merged',
         dataset_path='eval_all.json', out_dir='bench', descriptions_path='../../descriptions_cleaned.json',
         matcher_model='matcher.pt', max_length=16384, max_new_tokens=8192, batch_size=256,
         gpu_memory_utilization=0.9, variants='', constrain_ids=False, tag=''):
    """variants: extra comma-separated model names sharing the same weights
    (e.g. qwen3-32b-nothink after qwen3-32b), run without reloading.
    constrain_ids: decode picto_id from an enum of each instance's candidates.
    tag: suffix appended to the output names (e.g. '-c' for constrained runs)."""
    os.makedirs(out_dir, exist_ok=True)
    logger = logging.getLogger('bench')
    logger.addHandler(logging.StreamHandler(sys.stderr))
    logger.setLevel(logging.INFO)

    path, parser, _ = MODELS[model_name]
    start = time.perf_counter()
    llm = llm_backend.Backend.for_name('vllm', path, max_length=max_length, reasoning_parser=parser,
                                       gpu_memory_utilization=gpu_memory_utilization)
    load_time = time.perf_counter() - start
    matcher = Matcher(matcher_model, device='cpu')
    descriptions = read_descriptions(descriptions_path)
    instances = [x for x in read_json(dataset_path) if x.get('picto')]

    names = [model_name] + [v for v in variants.split(',') if v]
    for name in names:
        assert MODELS[name][0] == path, f'{name} does not share weights with {model_name}'
        llm.parser = llm_backend.ReasoningParser.for_name(MODELS[name][1], llm.tokenizer)
        reasoning = MODELS[name][2]
        # Without reasoning, a JSON answer never needs thousands of tokens: a cap
        # stops the rare repetition loops (Mistral) from stalling a whole batch.
        step_tokens = min(max_new_tokens, 2048) if reasoning == 'no' else max_new_tokens
        for config in configs.split(','):
            draft, review = config.split('-')
            pipeline = Pipeline(llm, matcher, descriptions, logger, draft=draft, review=review,
                                reasoning=reasoning, max_new_tokens=step_tokens,
                                constrain_ids=constrain_ids)
            tokens_before = llm.generated_tokens
            t0 = time.perf_counter()
            results = []
            for i in range(0, len(instances), batch_size):
                batch = instances[i:i + batch_size]
                ids = [f'{dataset_path}:{i + j}' for j in range(len(batch))]
                results += pipeline.run(batch, ids)
            wall = time.perf_counter() - t0
            out_path = f'{out_dir}/{name}__{config}{tag}.parquet'
            if results:
                Dataset.from_list(results).to_parquet(out_path)
            record = {
                'model': name, 'config': config + tag, 'constrain_ids': constrain_ids, 'n_in': len(instances), 'n_ok': len(results),
                'wall_s': round(wall, 1), 's_per_sentence': round(wall / len(instances), 3),
                'gen_tokens': llm.generated_tokens - tokens_before,
                'gen_tokens_per_sentence': round((llm.generated_tokens - tokens_before) / len(instances), 1),
                'step_s': {k: round(v, 1) for k, v in pipeline.timings.items()},
                'load_s': round(load_time, 1), 'output': out_path,
            }
            print(json.dumps(record), flush=True)
            with open(f'{out_dir}/results.jsonl', 'a') as fp:
                fp.write(json.dumps(record) + '\n')
    llm.cleanup()


if __name__ == '__main__':
    from fire import Fire
    Fire(main)
