import os
from pathlib import Path
import csv
import json
import sys
import traceback
import logging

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

def setup_logger(log_file=None, log_level='INFO'):
    logger = logging.getLogger('llm_text2picto_review_visual')
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    ch = logging.StreamHandler(sys.stderr)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger

schemas = {
    'lemma+definition': {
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
    'lemma+picto': {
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
}

prompts = {
    "concepts_for_rag": f'''Objective: convert the text to a sequence of pictograms for Augmentative and Alternative Communication (AAC).

- Create a list of concepts (words or groups of words) that would be useful for representing the meaning of the text
- Use frequent and simple words likely to appear in a reduced lexicon
- Add synonyms and split versions of complex concepts
- Add hypernyms or more generic concepts for named entities
- Add salient properties for named entities or concepts that appear multiple times in the text
- Add split versions of numbers
- Add variants with negation and antonyms when appropriate
- Always represent tense as a time marker (past, future, ...) before the verb in base form. Do not add a marker for present tense. Never use conjugated auxiliaries or inflected verbs. Example: 'j'ai mangé' → 'past eat', 'je mange' → 'eat'
- If the text is a question, always add an explicit 'question' marker. Example: 'Tu manges ?' → 'you eat question'
- Add explicit modality, negation, location, manner markers if needed
- Replace expressions with their idiomatic meaning
- Generate a sequence of English lemmas with corresponding definitions for all concept candidates.
- Do not generate more than 5 alternatives for each input content word

Examples:
- John => person, individual, masculine (do not use first_name if referencing a person)
- Mickael Jackson => person, singer, music, USA
- Paris => city, capital, France
- 12345 => 12000, 12, thousand, 300, 45
- detach => not attach
- j'ai mangé => past, eat
- Tu manges ? => you, eat, question

Output a single JSON list with the schema:
{json.dumps(schemas["lemma+definition"])}

Input text (in {source_language}):
''',
    "review_picto": f'''You are reviewing a first-draft pictogram sequence for Augmentative and Alternative Communication (AAC), already annotated by a first pass. Your job is to CORRECT it, not regenerate it from scratch. Stay conservative: only change what genuinely needs changing.

    Some entries in the proposed sequence and candidate list include a `description` field: a literal, factual description of what the pictogram depicts visually. Use it only for two purposes: (a) to judge whether a pictogram's actual visual depiction would confuse or mislead a reader instead of helping them, and (b) to choose between several pictograms proposed for the same lemma. Never use it to invent new concepts, attributes, or narrative details.

    Output the complete, final, ordered sequence of pictograms (not a diff, not a list of changes) using ids from the candidate list below.

    Review operations, in order of priority:
    1. KEEP unchanged any pictogram from the proposed sequence that correctly and adequately represents a concept in the text, even if a "better" alternative exists in the candidates. Do not fix what isn't broken. The ONLY two exceptions to this default are rule 2c (its own depiction is confusing and the concept is non-essential) and rule 5 (deduplicating two pictograms proposed for the identical lemma) below — outside of those two specific cases, "a better alternative exists" is never a valid reason to change a pictogram that is otherwise correct.
    2. REMOVE a pictogram from the proposed sequence if:
    a) it is truly redundant or non-essential: a repeated marker, a filler word, an auxiliary, a determiner, or a purely grammatical preposition that carries no meaning on its own (e.g. 'de' in possession, 'à' before an indirect object)
    b) it has NO basis in the text — it does not correspond to any word, concept, or entity actually mentioned. A pictogram must always be traceable to something in the text; never keep one merely because it sounds plausible or fits the general topic
    c) its visual depiction (per its `description` field) is confusing or misleading for a reader AND the concept it represents is not essential to understanding the sentence. Only remove for this reason when both conditions hold — never remove a core noun, entity, the main verb, or a concept critical to comprehension solely because its depiction is imperfect
    Never remove a core noun, entity, or a location/direction/containment preposition (dans, dedans, sur, sous, devant, derrière, etc.) — these are never filler and always change the meaning if dropped.
    3. REPLACE a pictogram if it is factually wrong for its concept (wrong sense) or creates a contresens (opposite meaning of the text) — even if the wrong pictogram seems "close enough" or superficially related, a wrong-sense pictogram is a critical error, not an acceptable approximation. Do not replace merely to find a marginally better fit (rule 5 below is the one and only exception, and only for the identical-lemma case it describes).
    4. ADD a missing pictogram from the candidates if a concept critical to comprehension is absent from the proposed sequence: a core noun/entity (subject, object, key participant — including the final object of the sentence), a location/manner marker changing the meaning, a tense/negation/question marker, or the main verb.
    5. DEDUPLICATE by lemma: if the proposed sequence proposes a pictogram for a lemma, and one or more candidates offer a DIFFERENT pictogram for that EXACT same lemma, keep only ONE of them — whichever `description` most clearly and unambiguously depicts the concept — and drop the other(s). Never output two pictograms for the same lemma. This rule applies ONLY to this identical-lemma situation; it is never a general license to swap a pictogram for a "better" one under a different or related lemma — that stays forbidden by rule 1.

    Guiding principles for all four operations:
    - Never omit the core nouns and entities that form the main predicate's arguments (subject, object, key participants), including objects placed at the end of the sentence — represent them even with an approximate or composed pictogram if no exact one exists
    - Never drop prepositions or adverbs encoding location, direction, or containment
    - When representing a named entity with no exact matching pictogram, use ONLY a generic category grounded in what the text explicitly states about it (e.g. profession, role, gender) — never invent unstated attributes, traits, or narrative details not present in the text
    - Only include modality/negation markers when their absence would change or lose meaning of the text — do not add one for every candidate that offers one
    - Represent tense as a time marker (past, future...) before the verb in base form; no marker for present tense; never use conjugated/inflected forms
    - If the text is a question, keep or add an explicit 'question' marker
    - Replace pronouns/coreferences with antecedents, and named entities with hypernyms if no exact pictogram exists
    - Replace idiomatic expressions with their meaning, not a literal picto-by-picto translation
    - Do not replace or approximate numbers
    - Each pictogram should appear once, unless the same concept is repeated in the text
    - Preserve the natural order of the text's meaning
    - The `description` field is only ever grounds for action under rule 2c (removing a confusing, non-essential depiction) or rule 5 (deduplicating an identical lemma) — never treat "this candidate has a clearer description" as a reason to touch a pictogram outside those two specific cases

    Example of a correct review:
    Text: "le chat est dans la boîte"
    Proposed sequence:
    [{{"lemma": "cat", "picto_id": "121"}}, {{"lemma": "be", "picto_id": "122"}}, {{"lemma": "in", "picto_id": "123"}}, {{"lemma": "the", "picto_id": "124"}}, {{"lemma": "box", "picto_id": "125"}}]
    Candidates:
    [{{"lemma": "cat", "picto_id": "121"}}, {{"lemma": "in", "picto_id": "123"}}, {{"lemma": "box", "picto_id": "125"}}, {{"lemma": "dog", "picto_id": "146"}}, {{"lemma": "outside", "picto_id": "147"}}]
    Reviewed:
    [{{"lemma": "cat", "picto_id": "121"}}, {{"lemma": "in", "picto_id": "123"}}, {{"lemma": "box", "picto_id": "125"}}]
    (removed "be" and "the": grammatical filler with no standalone meaning; kept "in": encodes containment, never drop it)

    Example of over-segmentation to avoid when adding pictograms:
    Text: "il est très content"
    Proposed sequence:
    [{{"lemma": "he", "picto_id": "126"}}, {{"lemma": "be", "picto_id": "122"}}, {{"lemma": "very", "picto_id": "127"}}, {{"lemma": "content", "picto_id": "128"}}]
    Candidates:
    [{{"lemma": "he", "picto_id": "126"}}, {{"lemma": "happy", "picto_id": "129"}}, {{"lemma": "content", "picto_id": "128"}}, {{"lemma": "very", "picto_id": "127"}}]
    Reviewed:
    [{{"lemma": "he", "picto_id": "126"}}, {{"lemma": "happy", "picto_id": "129"}}]

    Example of essential concepts to never remove:
    Text: "Marie a pris le livre sur la table"
    Proposed sequence:
    [{{"lemma": "Marie", "picto_id": "130"}}, {{"lemma": "past", "picto_id": "131"}}, {{"lemma": "take", "picto_id": "132"}}, {{"lemma": "book", "picto_id": "133"}}, {{"lemma": "on", "picto_id": "134"}}, {{"lemma": "table", "picto_id": "135"}}]
    Candidates:
    [{{"lemma": "Marie", "picto_id": "130"}}, {{"lemma": "past", "picto_id": "131"}}, {{"lemma": "take", "picto_id": "132"}}, {{"lemma": "book", "picto_id": "133"}}, {{"lemma": "on", "picto_id": "134"}}, {{"lemma": "table", "picto_id": "135"}}, {{"lemma": "girl", "picto_id": "148"}}]
    Reviewed:
    [{{"lemma": "Marie", "picto_id": "130"}}, {{"lemma": "past", "picto_id": "131"}}, {{"lemma": "take", "picto_id": "132"}}, {{"lemma": "book", "picto_id": "133"}}, {{"lemma": "on", "picto_id": "134"}}, {{"lemma": "table", "picto_id": "135"}}]
    (removing "book" or "on" would be a critical error)

    Example of a dropped final object to avoid:
    Text: "nous avons exploré divers genres"
    Proposed sequence:
    [{{"lemma": "we", "picto_id": "136"}}, {{"lemma": "past", "picto_id": "131"}}, {{"lemma": "explore", "picto_id": "137"}}]
    Candidates:
    [{{"lemma": "we", "picto_id": "136"}}, {{"lemma": "past", "picto_id": "131"}}, {{"lemma": "explore", "picto_id": "137"}}, {{"lemma": "genre", "picto_id": "138"}}]
    Reviewed:
    [{{"lemma": "we", "picto_id": "136"}}, {{"lemma": "past", "picto_id": "131"}}, {{"lemma": "explore", "picto_id": "137"}}, {{"lemma": "genre", "picto_id": "138"}}]
    (the final object "genres" must not be dropped)

    Example of ungrounded pictograms to remove:
    Text: about someone's physical prowess and unmatched agility
    Proposed sequence:
    [{{"lemma": "person", "picto_id": "149"}}, {{"lemma": "strong", "picto_id": "150"}}, {{"lemma": "magician", "picto_id": "139"}}, {{"lemma": "soldier", "picto_id": "140"}}, {{"lemma": "brave", "picto_id": "141"}}, {{"lemma": "city", "picto_id": "142"}}, {{"lemma": "know", "picto_id": "143"}}, {{"lemma": "agile", "picto_id": "151"}}]
    Candidates:
    [{{"lemma": "person", "picto_id": "149"}}, {{"lemma": "strong", "picto_id": "150"}}, {{"lemma": "magician", "picto_id": "139"}}, {{"lemma": "soldier", "picto_id": "140"}}, {{"lemma": "brave", "picto_id": "141"}}, {{"lemma": "city", "picto_id": "142"}}, {{"lemma": "know", "picto_id": "143"}}, {{"lemma": "agile", "picto_id": "151"}}]
    Reviewed:
    [{{"lemma": "person", "picto_id": "149"}}, {{"lemma": "strong", "picto_id": "150"}}, {{"lemma": "agile", "picto_id": "151"}}]
    (magician, soldier, brave, city, know must be removed: none of them correspond to anything stated in the text, even though they might sound plausible for a fictional character)

    Example of wrong-sense replacement needed:
    Text: "appréciation du cinéma" (liking, enjoying cinema)
    Proposed sequence:
    [{{"lemma": "cinema", "picto_id": "152"}}, {{"lemma": "respect", "picto_id": "144"}}]
    Candidates:
    [{{"lemma": "cinema", "picto_id": "152"}}, {{"lemma": "like", "picto_id": "145"}}, {{"lemma": "respect", "picto_id": "144"}}]
    Reviewed:
    [{{"lemma": "cinema", "picto_id": "152"}}, {{"lemma": "like", "picto_id": "145"}}]
    (a pictogram meaning "respect" (deference) is the wrong sense; replace it with one meaning liking/enjoying/interest)

    Example of removing a pictogram whose depiction is confusing and non-essential:
    Text: "le chat noir dort sur le canapé"
    Proposed sequence:
    [{{"lemma": "cat", "picto_id": "170", "description": "A black cat curled up asleep."}}, {{"lemma": "black", "picto_id": "171", "description": "A dark, blurry abstract splotch that does not clearly represent color or any recognizable object."}}, {{"lemma": "sleep", "picto_id": "172", "description": "A person lying down with closed eyes and a 'Z' symbol above their head."}}, {{"lemma": "on", "picto_id": "173"}}, {{"lemma": "sofa", "picto_id": "174"}}]
    Candidates:
    [{{"lemma": "cat", "picto_id": "170", "description": "A black cat curled up asleep."}}, {{"lemma": "black", "picto_id": "171", "description": "A dark, blurry abstract splotch that does not clearly represent color or any recognizable object."}}, {{"lemma": "sleep", "picto_id": "172", "description": "A person lying down with closed eyes and a 'Z' symbol above their head."}}, {{"lemma": "on", "picto_id": "173"}}, {{"lemma": "sofa", "picto_id": "174"}}]
    Reviewed:
    [{{"lemma": "cat", "picto_id": "170"}}, {{"lemma": "sleep", "picto_id": "172"}}, {{"lemma": "on", "picto_id": "173"}}, {{"lemma": "sofa", "picto_id": "174"}}]
    (removed "black": its depiction is a confusing abstract splotch that would mislead rather than help, and the color trait is not essential since the "cat" pictogram already depicts a black cat)

    Example of deduplication by lemma using the best description:
    Text: "il fait très chaud aujourd'hui"
    Proposed sequence:
    [{{"lemma": "hot", "picto_id": "180", "description": "A thermometer with red mercury rising to the top, indicating high temperature."}}]
    Candidates:
    [{{"lemma": "hot", "picto_id": "181", "description": "A yellow sun with wavy red heat lines radiating outward."}}, {{"lemma": "hot", "picto_id": "180", "description": "A thermometer with red mercury rising to the top, indicating high temperature."}}]
    Reviewed:
    [{{"lemma": "hot", "picto_id": "181"}}]
    (both 180 and 181 represent "hot"; the sun-with-heat-lines depiction is clearer and more universally recognizable than the thermometer, so keep 181 and drop 180 — never output both for the same lemma)

    Output a single JSON list with the schema:
    {json.dumps(schemas["lemma+picto"])}

    Proposed sequence:
    {{proposed}}

    Candidates:
    {{candidates}}
'''
}


class ParseError(Exception):
    pass


def parse_json(response):
    response = response.strip()
    if response.startswith("```"):
        response = response.split("\n", 1)[1]
        response = response.rsplit("```", 1)[0]
    return json.loads(response)


def read_descriptions(path):
    """Load a picto_id -> visual description map from either a JSON file
    ({picto_id: description}) or a TSV file (picto_id\tdescription per line,
    same format as matcher.py's description_lexicon_path)."""
    if path.endswith('.csv') or path.endswith('.tsv'):
        descriptions = {}
        with open(path, encoding='utf-8') as fp:
            reader = csv.reader(fp, delimiter='\t')
            for picto, description in reader:
                descriptions[picto] = description
        return descriptions
    return read_json(path)


def enrich_with_descriptions(items, descriptions):
    """Return a copy of items with a 'description' key added when a visual
    description is available for their picto_id, omitted otherwise."""
    enriched = []
    for item in items:
        item = dict(item)
        description = descriptions.get(str(item['picto_id']))
        if description:
            item['description'] = description
        enriched.append(item)
    return enriched


def main(
        output_path: str,
        model: str = 'openai/gpt-oss-120b',
        matcher_model: str = 'matcher.pt',
        descriptions_path: str = None,
        dataset_path: str = 'Propicto/propicto-commonvoice',
        dataset_split: str = 'train',
        text_column: str = 'text',
        result_column: str = 'pictos',
        rag_kbest: int = 5,
        rag_max: int = 50,
        resume: bool = False,
        num_shards: int = 1,
        shard: int = 0,
        save_every: int = 10,
        debug: bool = False,
        reasoning: str = 'low',
        reasoning_parser: str = 'gpt-oss',
        backend: str = 'vllm',
        max_length: int = 16384,
        gpu_memory_utilization: float = 0.95,
        offline: bool = False,
        log_file: str = None,
        log_level: str = 'INFO',
    ):
    logger = setup_logger(log_file, log_level)
    logger.info("Starting llm_text2picto_review_visual")
    logger.info("output_path=%s model=%s dataset_path=%s",
                output_path, model, dataset_path)

    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        path = Path(__file__).resolve().parent
        model = str(path / "models" / model)
        logger.info("Running in offline mode. Loading model from %s", model)

    if num_shards > 1:
        base, ext = os.path.splitext(output_path)
        output_path = f"{base}_{shard}{ext}"

    def log(*args):
        if debug: print('DEBUG', *args, file=sys.stderr)

    assert num_shards >= 1
    assert shard >= 0 and shard < num_shards

    log('schemas', json.dumps(schemas, indent=2, ensure_ascii=False))
    log('prompts', json.dumps(prompts, indent=2, ensure_ascii=False))

    if descriptions_path is None:
        descriptions_path = str(Path(__file__).resolve().parents[2] / 'descriptions_cleaned.json')

    if os.path.exists(descriptions_path):
        descriptions = read_descriptions(descriptions_path)
        logger.info("Loaded %d visual descriptions from %s", len(descriptions), descriptions_path)
    else:
        descriptions = {}
        logger.warning("Descriptions file not found at %s, visual review rules will not apply", descriptions_path)

    llm = llm_backend.Backend.for_name(backend, model, max_length=max_length, reasoning_parser=reasoning_parser, gpu_memory_utilization=0.95)

    matcher = Matcher(matcher_model, device='cpu')
    logger.info("Matcher loaded from %s", matcher_model)

    if dataset_path.endswith('.parquet'):
        instances = Dataset.from_parquet(dataset_path)
    elif dataset_path.endswith('.json'):
        instances = read_json(dataset_path)
        instances = instances[shard::num_shards]
    else:
        instances = load_dataset(dataset_path, split=dataset_split).shard(num_shards, shard)

    logger.info("Dataset loaded: %d instances", len(instances))

    # Filter out instances without a picto proposal
    instances_with_picto = [inst for inst in instances if inst.get('picto')]
    skipped = len(instances) - len(instances_with_picto)
    if skipped:
        logger.info("Skipped %d instances with empty/missing picto field", skipped)
    instances = instances_with_picto

    if not instances:
        logger.warning("No instances with picto field, nothing to do")
        return

    processed = []
    done = set()

    if resume and os.path.exists(output_path):
        processed = list(Dataset.from_parquet(output_path))
        for instance in processed:
            done.add(instance['id'])
        logger.info("Resume mode: %d already done", len(done))

    def save(processed):
        saved = Dataset.from_list(processed)
        saved.to_parquet(output_path)

    batches = [instances[i:i+BATCH_SIZE] for i in range(0, len(instances), BATCH_SIZE)]
    success = num = 0
    progress_bar = tqdm(batches)
    for batch_id, batch in enumerate(progress_bar):
        instance_ids = [f'{dataset_path}:{dataset_split}:{batch_id * BATCH_SIZE + i}' for i, _ in enumerate(batch)]
        batch = [(iid, b) for iid, b in zip(instance_ids, batch) if iid not in done]
        if not batch: continue
        instance_ids, batch = zip(*batch)

        try:
            # Step 1: generate concept candidates (lemma + definition)
            messages = [
                [{
                "role": "user",
                "content": prompts["concepts_for_rag"] + instance[text_column],
            }] for instance in batch
            ]

            responses = [r[1] for r in llm.inference_batch(messages, schemas["lemma+definition"])]
            all_definitions = []
            valid_batch = []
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
                    logger.error("Step 1 parse error %s: %s", instance_id, e)

            batch, instance_ids, responses = valid_batch, valid_instance_ids, valid_responses
            if not batch:
                logger.warning("All instances in batch %d failed step 1, skipping", batch_id)
                continue

            # Step 2: RAG matching — find candidate pictograms in the lexicon
            # (definition embeddings only; visual descriptions are never used for retrieval)
            all_lengths = [len(defs) for defs in all_definitions]
            flat_definitions = [d for defs in all_definitions for d in defs]

            flat_found = matcher.match(flat_definitions, kbest=rag_kbest)
            offset = 0
            all_found = []
            for length in all_lengths:
                all_found.append(flat_found[offset:offset+length])
                offset += length
            batch_infer = []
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

            # Step 3: review the proposed pictogram sequence, using visual descriptions
            messages = []
            for i, (instance, response_step1, candidates) in enumerate(zip(batch, responses, batch_infer)):
                # Look up the proposed pictograms to get lemma and definition
                proposed_ids = instance.get('picto', [])
                proposed = matcher.lookup(proposed_ids)
                logger.info("Instance %s: proposed=%d resolved=%d",
                            instance_ids[i],
                            len(proposed_ids), len(proposed))
                # Inject proposed pictos into the candidate pool so the LLM can keep them
                seen = {c['picto_id'] for c in candidates}
                injected = [p for p in proposed if p['picto_id'] not in seen]
                candidates = injected + candidates
                if len(candidates) > rag_max:
                    candidates = candidates[:rag_max]
                # Attach visual descriptions (when available) for the review step only
                candidates = enrich_with_descriptions(candidates, descriptions)
                proposed = enrich_with_descriptions(proposed, descriptions)
                batch_infer[i] = candidates
                proposed_json = json.dumps(proposed, ensure_ascii=False)
                # Build the review prompt with the proposed sequence as starting point
                review_content = prompts["review_picto"].replace("{proposed}", proposed_json).replace("{candidates}", json.dumps(candidates))
                messages.append([
                    {"role": "user", "content": prompts["concepts_for_rag"] + instance[text_column]},
                    {"role": "assistant", "content": response_step1},
                    {"role": "user", "content": review_content},
                ])

            responses = [r[1] for r in llm.inference_batch(messages, schemas["lemma+picto"], max_new_tokens=8192)]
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
                    out['flags'] = {'do_rag': True, 'visual_review': True}
                    out["classe"] = instance.get("classe", "unknown")
                    log('final', instance_id, json.dumps(out, indent=2))
                    processed.append(out)
                    success += 1
                    if 'picto' in instance:
                        proposed_set = set(str(p) for p in instance['picto'])
                        selected_set = set(pictos)
                        kept = proposed_set & selected_set
                        removed = proposed_set - selected_set
                        added = selected_set - proposed_set
                        logger.debug("Instance %s: proposed=%d kept=%d removed=%d added=%d",
                                     instance_id, len(proposed_set), len(kept), len(removed), len(added))
                except Exception as e:
                    logger.error("Step 3 parse error %s: %s", instance_id, e)

        except (json.JSONDecodeError, UnicodeDecodeError, AssertionError, jsonschema.exceptions.ValidationError) as e:
            logger.error('Pipeline error for %s: %s', instance_id, e)
            traceback.print_exc()
        num += 1
        if num % save_every == 0:
            save(processed)
            logger.info("Saved checkpoint at %d instances", len(processed))
        progress_bar.set_postfix({'ok': success / num})
    logger.info("Done: %d/%d successful", success, num)
    save(processed)
    llm.cleanup()


if __name__ == '__main__':
    from fire import Fire
    Fire(main)
