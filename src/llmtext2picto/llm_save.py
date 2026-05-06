import os
from pathlib import Path
import re
import json
import sys
import traceback
import time
import json
from copy import deepcopy
from typing import List
import itertools

from jsonschema import validate
import jsonschema

from tqdm import tqdm
from datasets import load_dataset, Dataset, disable_progress_bar
disable_progress_bar()

from llmtext2picto.utils import read_json
from matcher import Matcher 

import llm_backend

source_language = 'French'

schemas = {
    'lemma+definition': { # array of pairs of (lemma, definition)
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "lemma": {"type": "string"},
                "definition": {"type": "string"}
            },
            "required": ["lemma", "definition"]
        }
    },
    'lemma+picto': { # array of pairs of (lemma, picto_id)
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "lemma": {"type": "string"},
                "picto_id": {"type": "string"}
            },
            "required": ["lemma", "picto_id"]
        }
    },
    'evaluation': { # evaluation criteria with integer value
        "type": "object",
        "properties": {
            "recall": {"type": "integer"},
            "precision": {"type": "integer"},
            "order": {"type": "integer"},
            "adequacy": {"type": "integer"},
            "specificity": {"type": "integer"},
            "entities": {"type": "integer"},
            "modality": {"type": "integer"},
            "core-meaning": {"type": "integer"},
        },
        "required": ["recall", "precision", "order", "adequacy", "specificity", "entities", "modality", "core-meaning"]
    },
}
 
prompts = {
    "concepts": f'''Objective: convert the text to a sequence of pictograms for Augmentative and Alternative Communication (AAC).

- Replace pronouns and coreferences with antecdents
- Replace named entities with hypernyms or generic expressions and characterize them with salient properties 
- Refrain from using auxilaries, control verbs, determiners, prepositions when not required (boy be good => boy good)
- Add explicit tense, modality, negation, location, manner markers if needed
- Make sure you do not miss a concept from the input or introduce spurious concepts
- If the text is a question, make sure a question mark is used
- Replace expressions with their idiomatic meaning
- Generate a sequence of English lemmas with corresponding definitions for all concepts

Examples:
- Jane Doe => woman
- Mickael Jackson => person, singer, USA
- Paris => city, capital, France
- detach => not attach

Output a single JSON list with the schema:
{json.dumps(schemas["lemma+definition"])}

Input text (in {source_language}):
''',
    "concepts_for_rag": f'''Objective: convert the text to a sequence of pictograms for Augmentative and Alternative Communication (AAC).

- Create a list of concepts (words or groups of words) that would be useful for representing the meaning of the text
- Use frequent and simple words likely to appear in a reduced lexicon
- Add synonyms and split versions of complex concepts 
- Add hypernyms or more generic concepts for named entities
- Add salient properties for named entities or concepts that appear multiple times in the text
- Add split versions of numbers
- Add variants with negation and antonyms when appropriate
- Add explicit tense, modality, negation, question, location, manner markers if needed
- Replace expressions with their idiomatic meaning
- Generate a sequence of English lemmas with corresponding definitions for all concept candidates.
- Do not generate more than 5 alternatives for each input content word

Examples:
- John => person, individual, masculine (do not use first_name if referencing a person)
- Mickael Jackson => person, singer, music, USA
- Paris => city, capital, France
- 12345 => 12000, 12, thousand, 300, 45
- detach => not attach

Output a single JSON list with the schema:
{json.dumps(schemas["lemma+definition"])}

Input text (in {source_language}):
''',
    "select_picto": f'''Create a sequence of pictograms to represent the meaning of the text.

- Use the pictogram ids from the retrieved list below
- Replace pronouns and coreferences with antecdents
- Replace named entities with hypernyms or generic expressions if no pictogram is found for them
- Use salient properties to qualify identical pictograms referring different concepts
- Refrain from using auxilaries, control verbs, determiners, prepositions when not required (boy be good => boy good)
- Replace expressions with their idiomatic meaning
- Add explicit tense, modality, negation, location, manner markers if needed
- Make sure you do not miss a concept from the input or introduce spurious concepts
- Compose multiple pictograms for a concept if none corresponds to the concept
- If the text is a question, make sure a question mark is used
- Check that the visual description of the pictograms match the meaning you intended
- Do not replace or approximate numbers
- Only output each pictogram once

Output a single JSON list with the schema:
{json.dumps(schemas["lemma+picto"])}

Candidates:
''',
    "evaluate": f'''Evaluation of sequence of pictograms for Augmentative and Alternative Communication (AAC).

Given the sequence of pictograms and the text, give a rating from 1 (low) to 5 (high) for each of those criteria:
- Recall: all concepts from the text are represented in the pictograms (1=no text concept found in pictograms, 5=all text maps to pictograms)
- Precision: all concepts from the pictograms come from the text (1=no pictogram concept found in text, 5=all pictograms map to text)
- Order: the order of the pictograms is natural for conveying the meaning of the text (1=order is completely messed up, 5=natural order is respected)
- Adequacy: each of the pictograms represent the correct meaning of the concept in the text (1=no relation between pictograms and polysemic text concepts, 5=all pictograms map to the correct sense of the polysemic text concepts)
- Specificity: each pictogram represents a concept of the text with the correct degree of specificity (1=pictograms represent overly general concepts, 5=pictograms represent the correct level of abstraction)
- Entities: named entities are replaced with generic entities when appropriate (1=named entities are represented as is in pictograms, 5=named entities are replaced with more general concepts)
- Modality: modality, such as interrogation, likelihood, ability, permission, request, capacity, suggestion, order, obligation, necessity, possibility or advice, is conveyed by one of the concepts (1=modality is missing, 5=modality is well respected or absent from the text)
- Core meaning: the main predicate and its arguments in the text are represented in the pictograms (1=core concepts are missing, 5=all core concepts are represented)

Output a single JSON list with the schema:
{json.dumps(schemas["evaluation"])}

Text (in {source_language}):
'''
}

class ParseError(Exception):
    pass

def main(
        output_path: str, 
        model: str = 'openai/gpt-oss-120b', 
        matcher_model: str = 'matcher.pt',
        dataset_path: str = 'Propicto/propicto-commonvoice', 
        dataset_split: str = 'validation', 
        text_column: str = 'text', 
        result_column: str = 'pictos', 
        do_rag: bool = False,
        do_eval: bool = False,
        rag_kbest: int = 3,
        rag_max: int = 200,
        resume: bool = False,
        num_shards: int = 1, 
        shard: int = 0, 
        save_every: int = 100, 
        debug: bool = False, 
        reasoning: str = 'low', 
        reasoning_parser: str = 'gpt-oss', 
        backend: str = 'vllm',
        offline: bool = False,
    ):
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        path = Path(__file__).resolve().parent
        model = str(path / "models" / model)
        print(f"Running in offline mode. Loading model from {model}")
    if num_shards > 1:
        print(f" Num shards: {num_shards}, shard: {shard}", file=sys.stderr)
        base, ext = os.path.splitext(output_path)
        output_path = f"{base}_{shard}.{ext}"
    def log(*args):
        if debug: print('DEBUG', *args, file=sys.stderr)

    assert num_shards >= 1
    assert shard >= 0 and shard < num_shards

    log('schemas', json.dumps(schemas, indent=2, ensure_ascii=False))
    log('prompts', json.dumps(prompts, indent=2, ensure_ascii=False))

    llm = llm_backend.Backend.for_name(backend, model, reasoning_parser=reasoning_parser)

    matcher = Matcher(matcher_model, device='cpu')

    if dataset_path.endswith('.parquet'):
        instances = Dataset.from_parquet(dataset_path)
    elif dataset_path.endswith('.json'):
        instances = read_json(dataset_path)
        instances = instances[shard::num_shards]  # shard interleaved
    else:
        instances = load_dataset(dataset_path, split=dataset_split).shard(num_shards, shard)

    processed = []
    done = set()
    if resume and os.path.exists(output_path):
        processed = list(Dataset.from_parquet(output_path))
        for instance in processed:
            done.add(instance['id'])
        print('DONE', len(done), file=sys.stderr)

    def save(processed):
        saved = Dataset.from_list(processed)
        saved.to_parquet(output_path)
    success = num = 0
    progress_bar = tqdm(instances)
    for instance_id, instance in enumerate(progress_bar):
        if instance[text_column] is None: continue
        instance_id = f'{dataset_path}:{dataset_split}:{instance_id}'
        if instance_id in done: 
            print('SKIP', instance_id, file=sys.stderr)
            continue
        response = ''
        try:
            if do_rag:
                messages = [{
                    "role": "user",
                    "content": prompts["concepts_for_rag"] + instance[text_column],
                }]
                start_time_first = time.time()
                _, response = llm.inference(messages, schemas["lemma+definition"], reasoning="no")
                log('step_1', instance_id, response)
                print("step 1", time.time() - start_time_first)
                messages.append({
                    "role": "assistant",
                    "content": response,
                })

                parsed = json.loads(response)

                assert len(parsed) > 0
                validate(instance=parsed, schema=schemas["lemma+definition"])
                
                definitions = [x['lemma'] + ': ' + x['definition'] for x in parsed]
                matcher_time = time.time()
                found = matcher.match(definitions, kbest=rag_kbest)
                print("Matcher ", time.time() - matcher_time)
                matcher_time = time.time()
                # limit total number of candidates
                seen = set()
                candidates = []
                for depth in range(rag_kbest):
                    for item in found:
                        item[depth]['query'] = item[depth]['query'].split(':')[0] # limit to lemma
                        if item[depth]['picto_id'] not in seen:
                            candidates.append(item[depth])
                            seen.add(item[depth]['picto_id'])
                        if len(candidates) >= rag_max: break
                    if len(candidates) >= rag_max: break
                print("Durée match", time.time() - matcher_time)
                print(len(definitions), len(llm.tokenizer.encode(json.dumps(candidates))))
                log('candidates', instance_id, len(candidates), candidates)
                candidates_as_dict = {x['picto_id']: x for x in candidates}
                messages.append({
                    "role": "user",
                    "content": prompts["select_picto"] + json.dumps(candidates), 
                })
                
                starting_inference = time.time()
                _, response = llm.inference(messages, schemas["lemma+picto"], reasoning=reasoning)
                print("Durée seconde request", time.time() - starting_inference)
                log('selection', instance_id, response)
                messages.append({
                    "role": "assistant",
                    "content": response,
                })

                parsed = json.loads(response)

                assert len(parsed) > 0
                validate(instance=parsed, schema=schemas["lemma+picto"])

                pictos = [x['picto_id'] for x in parsed]

                assert all([picto in candidates_as_dict for picto in pictos]), "picto not found"

                tokens = [candidates_as_dict[x]['lemma'].replace(' ', '_') for x in pictos]
                instance['llm-messages'] = messages

            else:
                messages = [{
                    "role": "user",
                    "content": prompts["concepts"] + instance[text_column],
                }]
                
                _, response = llm.inference(messages, schemas["lemma+definition"], reasoning=reasoning)
                log('concepts', instance_id, response)
                messages.append({
                    "role": "assistant",
                    "content": response,
                })

                parsed = json.loads(response)

                assert len(parsed) > 0
                validate(instance=parsed, schema=schemas["lemma+definition"])
                
                definitions = [x['lemma'] + ': ' + x['definition'] for x in parsed]
                found = matcher.match(definitions, kbest=1)

                log('found', instance_id, json.dumps(found))

                pictos = [x[0]['picto_id'] for x in found]
                tokens = [x[0]['lemma'] for x in found]
                instance['llm-messages'] = messages

            if do_eval:
                info = matcher.get_info(pictos)
                log('info', instance_id, json.dumps(info, indent=2))

                messages = [{
                    "role": "user",
                    "content": prompts["evaluate"] + instance['text'] + '\n\nPictograms:\n' + json.dumps(info),
                }]

                _, response = llm.inference(messages, schemas["evaluation"], reasoning=reasoning)
                log('DEBUG eval', instance_id, response)

                parsed = json.loads(response)

                validate(instance=parsed, schema=schemas["evaluation"])
                instance['eval'] = parsed
                instance['eval']['average_score'] = sum(parsed.values()) / len(parsed)

            instance = instance.copy()
            instance[result_column] = pictos
            instance['tokens'] = ' '.join(tokens)
            instance['id'] = instance_id
            instance['flags'] = {'do_rag': do_rag, 'do_eval': do_eval}

            log('final', instance_id, json.dumps(instance, indent=2))

            processed.append(instance)
            success += 1
            print(instance)
            raise
        except (json.JSONDecodeError, UnicodeDecodeError, AssertionError, jsonschema.exceptions.ValidationError) as e:
            print('ERROR for', instance_id, instance[text_column], file=sys.stderr)
            print('Last response', response, file=sys.stderr)
            traceback.print_exc()

        num += 1
        if num % save_every == 0:
            save(processed)
        progress_bar.set_postfix({'ok': success / num})

    save(processed)
    llm.cleanup()


if __name__ == '__main__':
    from fire import Fire
    Fire(main)

