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
BATCH_SIZE = 32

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
- Cover ALL concepts in order without exception, especially the final ones — missing a concept is a critical error
- Compose multiple pictograms for a concept if none corresponds to the concept
- If the text is a question, make sure a question mark is used
- Do not replace or approximate numbers
- Only output each pictogram once, except if the same concept appears multiple times in the sentence.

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


def parse_json(response):
    response = response.strip()
    if response.startswith("```"):
        response = response.split("\n", 1)[1]  # enlève ```json
        response = response.rsplit("```", 1)[0]  # enlève ```
    return json.loads(response)


def main(
        output_path: str, 
        model: str = 'openai/gpt-oss-120b', 
        matcher_model: str = 'matcher.pt',
        dataset_path: str = 'Propicto/propicto-commonvoice', 
        dataset_split: str = 'train', 
        text_column: str = 'text', 
        result_column: str = 'pictos', 
        do_rag: bool = False,
        do_eval: bool = False,
        rag_kbest: int = 5,
        rag_max: int = 200,
        resume: bool = False,
        num_shards: int = 1, 
        shard: int = 0, 
        save_every: int = 10, 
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
        base, ext = os.path.splitext(output_path)
        output_path = f"{base}_{shard}{ext}"

    def log(*args):
        """ Debug function"""
        if debug: print('DEBUG', *args, file=sys.stderr)

    assert num_shards >= 1
    assert shard >= 0 and shard < num_shards

    log('schemas', json.dumps(schemas, indent=2, ensure_ascii=False))
    log('prompts', json.dumps(prompts, indent=2, ensure_ascii=False))

    # Build our llm backend
    llm = llm_backend.Backend.for_name(backend, model, reasoning_parser=reasoning_parser) 

    # Build the matcher on CPU ( gpu for the llm device)
    matcher = Matcher(matcher_model, device='cpu')

    # Read dataset
    if dataset_path.endswith('.parquet'):
        instances = Dataset.from_parquet(dataset_path)
    elif dataset_path.endswith('.json'):
        instances = read_json(dataset_path)
        instances = instances[shard::num_shards]
    else:
        instances = load_dataset(dataset_path, split=dataset_split).shard(num_shards, shard)
        

    # Build set of file
    processed = []
    done = set()

    # Build done to not compute the algorythme on existing files
    if resume and os.path.exists(output_path):
        processed = list(Dataset.from_parquet(output_path))
        for instance in processed:
            done.add(instance['id'])
        print('DONE', len(done), file=sys.stderr)

    # Build function to save processsed list
    def save(processed):
        saved = Dataset.from_list(processed)
        saved.to_parquet(output_path)

    # Build batch
    batches = [instances[i:i+BATCH_SIZE] for i in range(0, len(instances), BATCH_SIZE)]
    success = num = 0
    progress_bar = tqdm(batches) # progress Bar
    for batch_id, batch in enumerate(progress_bar):
        # Build batch with instance idea
        instance_ids = [f'{dataset_path}:{dataset_split}:{batch_id * BATCH_SIZE + i}' for i, _ in enumerate(batch)] 
        batch = [(iid, b) for iid, b in zip(instance_ids, batch) if iid not in done]
        if not batch: continue
        # Separate
        instance_ids, batch = zip(*batch)

        try:
            # Build all message
            messages = [
                [{
                "role": "user",
                "content": prompts["concepts_for_rag"] + instance[text_column],
            }] for instance in batch
            ]

            responses = [r[1] for r in llm.inference_batch(messages, schemas["lemma+definition"])]
            all_definitions = []
            valid_batch = []  # on garde les instances valides
            valid_instance_ids = []
            valid_responses = []
            for instance, instance_id, response in zip(batch, instance_ids, responses):
                try:
                    response = response.strip()
                    parsed = parse_json(response)
                    assert len(parsed) > 0
                    validate(instance=parsed, schema=schemas["lemma+definition"])
                    all_definitions.append([x['lemma'] + ': ' + x['definition'] for x in parsed])
                    valid_batch.append(instance)
                    valid_instance_ids.append(instance_id)
                    valid_responses.append(response)
                except Exception as e:
                    print(f"ERROR step1 {instance_id}: {e}", file=sys.stderr)

            # Remplacer batch, instance_ids, responses par les versions filtrées
            batch, instance_ids, responses = valid_batch, valid_instance_ids, valid_responses

            # Aplatir pour un seul appel matcher
            all_lengths = [len(defs) for defs in all_definitions]
            flat_definitions = [d for defs in all_definitions for d in defs]

            flat_found = matcher.match(flat_definitions, kbest=rag_kbest)
            # Build by instance
            offset = 0
            all_found = []
            for length in all_lengths:
                all_found.append(flat_found[offset:offset+length])
                offset += length
            batch_infer = []
            candidates_as_dict = {}
            for found in all_found:
                seen = set()
                candidates = []
                for depth in range(rag_kbest):
                    for item in found:
                        if item[depth]['picto_id'] not in seen:
                            candidates.append(item[depth])
                            seen.add(item[depth]['picto_id'])
                        if len(candidates) >= rag_max: break
                    if len(candidates) >= rag_max: break
                batch_infer.append(candidates)
            # On reconstruit les messages afin de lui redonner du context
            messages = [[
                {"role": "user", "content": prompts["concepts_for_rag"] + instance[text_column]},
                {"role": "assistant", "content": response_step1},
                {"role": "user", "content": prompts["select_picto"] + json.dumps(candidates)},
            ] for instance, response_step1, candidates in zip(batch, responses, batch_infer)]
            # On extrait les reponses
            responses = [r[1] for r in llm.inference_batch(messages, schemas["lemma+picto"])]
            for instance, instance_id, response2, candidates in zip(batch, instance_ids, responses, batch_infer):
                candidates_as_dict = {x['picto_id']: x for x in candidates}
                log('selection', instance_id, response2)
                try:
                    parsed2 = parse_json(response2)
                    assert len(parsed2) > 0
                    validate(instance=parsed2, schema=schemas["lemma+picto"])
                    pictos = [x['picto_id'] for x in parsed2]
                    assert all(picto in candidates_as_dict for picto in pictos), "picto not found"
                    tokens = [candidates_as_dict[x]['lemma'].replace(' ', '_') for x in pictos]
                    out = instance.copy()
                    out[result_column] = pictos
                    out['tokens'] = ' '.join(tokens)
                    out['id'] = instance_id
                    out['flags'] = {'do_rag': do_rag, 'do_eval': do_eval}
                    out["classe"] = instance.get("classe", "unknown")
                    log('final', instance_id, json.dumps(out, indent=2))
                    processed.append(out)
                    success += 1
                    # print(f"Original : {instance[text_column]}")
                    # print(f"Lemmas   : {out['tokens']}")
                    # print()
                except Exception as e:
                    print(f"ERROR {instance_id}: {e}", file=sys.stderr)
            
        except (json.JSONDecodeError, UnicodeDecodeError, AssertionError, jsonschema.exceptions.ValidationError) as e:
            print('ERROR for', instance_id, instance[text_column], file=sys.stderr)
            print('Last response', response, file=sys.stderr)
            traceback.print_exc()
        num += 1
        if num % save_every == 0:
            save(processed)
        progress_bar.set_postfix({'ok': success / num})
    print("coucou", output_path, len(processed))
    print(processed)
    save(processed)
    llm.cleanup()


if __name__ == '__main__':
    from fire import Fire
    Fire(main)

