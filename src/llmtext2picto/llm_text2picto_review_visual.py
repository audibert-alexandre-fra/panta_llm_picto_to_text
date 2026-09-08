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
    "review_picto": f'''You are reviewing a first-draft pictogram sequence for Augmentative and Alternative
    Communication (AAC). Correct it, do not regenerate it. The proposed sequence is a reasonable
    draft: fix what is wrong or missing rather than re-deciding choices that already work.

    Some entries include a `description` field: a literal account of what the pictogram depicts.
    Use it to judge whether a depiction would confuse a reader, and to choose between pictograms
    sharing a lemma. Never use it to invent concepts or attributes.

    Before keeping, replacing or adding any pictogram, check its description against what the
    sentence is about. A depiction that does not fit the situation the text describes is the wrong
    pictogram, even when its lemma matches: many lemmas cover unrelated senses, and the depiction
    is what reveals which sense a pictogram carries. This check comes first: a contextually wrong
    pictogram is never rescued by being clear or concrete.

    Output the complete, final, ordered sequence of pictograms, using ids from the candidate list.

    Review operations:

    1. KEEP any pictogram that correctly represents a concept in the text.

    2. REMOVE a pictogram if:
       a) it is a determiner, an auxiliary, a repeated marker, or a purely grammatical preposition
          carrying no meaning on its own ('de' in possession, 'à' before an indirect object)
       b) it has no basis in the text — it corresponds to no word, concept or entity actually
          mentioned. Never keep one merely because it fits the general topic
       c) its depiction is confusing or misleading AND the concept is not essential to
          understanding the sentence
       Never remove a core noun, an entity, the main verb, or a preposition or adverb encoding
       location, direction or containment (dans, sur, sous, devant, derrière).

    3. REPLACE a pictogram with a candidate when:
       a) WRONG SENSE: it is factually wrong for its concept, or creates a contresens. A
          wrong-sense pictogram is a critical error, not an acceptable approximation.
       b) CLEARER DEPICTION: a candidate depicts the SAME lemma more clearly. Prefer, in order, a
          concrete recognisable scene over an abstract symbol; a depiction understandable without
          prior learning over a conventional sign; a depiction that could only mean this concept
          over one that could mean several.
       Case (b) applies only to the identical-lemma situation. Never output two pictograms for the
       same lemma.

    4. ADD a pictogram only when a concept the sentence cannot be understood without is entirely
       absent: an argument of the main predicate, the main verb, or a tense/negation/question
       marker the text requires. The proposed sequence is expected to already cover the text, so
       adding should be rare. Never add a pictogram merely because a candidate offers it. When a
       concept is genuinely missing, first pick the lemma that most directly names it as the text
       states it, then the clearest depiction for that lemma.

    5. REORDER pictograms whose position does not match the order of the text's meaning — a
       subordinate clause placed after the main clause when the text states it first, or a
       pictogram stranded out of place after others were removed. This repositions, it does not
       remove or replace.

    6. FINAL REMOVE. Once operations 1 to 5 are done, read the resulting sequence as a whole and
       ask, for each pictogram: would a reader still recover the message without it? A pictogram
       transcription should be as short as the meaning allows — every extra pictogram costs the
       reader effort. Drop intensifiers, redundant qualifiers, attributes already carried by
       another pictogram's depiction, and details the sentence does not hinge on. Keep every
       argument of the main predicate, the main verb, negation, tense and question markers, and
       anything encoding location or direction: these carry the meaning and are never dropped for
       brevity. When in doubt about a pictogram, keep it.

    7. FINAL ADD. Read the sequence one last time against the source text and check that every
        phrase head is represented: for each noun phrase, its head noun; for each clause, its verb.
        A head is what the phrase is about, not the words modifying it. If a head is missing, add
        it from the candidates. This pass is only for missing heads: do not use it to restore
        modifiers dropped by rule 6, and do not add anything that is not the head of a phrase in the
        text.
        Treat fixed expressions as a single unit with a single head. "Idée noire" is not an idea
        that is black, "petite souris" is not a small mouse, "coup de main" is not a blow: the head
        is the meaning of the whole expression, not of its parts. Represent that meaning, and never
        add a pictogram for a component word of a fixed expression.

    Principles:
    - Represent tense as a marker (past, future) before the verb in base form; no marker for
      present; never inflected forms
    - If the text is a question, keep or add a 'question' marker at the END of the sequence.
      Example: 'Tu manges ?' → you, eat, question
    - Replace pronouns with their antecedents, and named entities with a generic category grounded
      in what the text states (profession, role, gender), never an invented attribute
    - Replace idiomatic expressions with their meaning, not a literal picto-by-picto translation
    - Do not replace or approximate numbers
    - Each pictogram appears once, unless the concept is repeated in the text

    Example of a correct review:
    Text: "le chat est dans la boîte"
    Proposed sequence:
    [{{"lemma": "cat", "picto_id": "121"}}, {{"lemma": "be", "picto_id": "122"}}, {{"lemma": "in", "picto_id": "123"}}, {{"lemma": "the", "picto_id": "124"}}, {{"lemma": "box", "picto_id": "125"}}]
    Candidates:
    [{{"lemma": "cat", "picto_id": "121"}}, {{"lemma": "in", "picto_id": "123"}}, {{"lemma": "box", "picto_id": "125"}}, {{"lemma": "dog", "picto_id": "146"}}, {{"lemma": "outside", "picto_id": "147"}}]
    Reviewed:
    [{{"lemma": "cat", "picto_id": "121"}}, {{"lemma": "in", "picto_id": "123"}}, {{"lemma": "box", "picto_id": "125"}}]
    (removed "be" and "the": grammatical filler; kept "in": encodes containment)

    Example of over-segmentation to avoid:
    Text: "il est très content"
    Proposed sequence:
    [{{"lemma": "he", "picto_id": "126"}}, {{"lemma": "be", "picto_id": "122"}}, {{"lemma": "very", "picto_id": "127"}}, {{"lemma": "content", "picto_id": "128"}}]
    Candidates:
    [{{"lemma": "he", "picto_id": "126"}}, {{"lemma": "happy", "picto_id": "129"}}, {{"lemma": "content", "picto_id": "128"}}, {{"lemma": "very", "picto_id": "127"}}]
    Reviewed:
    [{{"lemma": "he", "picto_id": "126"}}, {{"lemma": "happy", "picto_id": "129"}}]

    Example of a depiction that does not fit the context:
    Text: "j'ai mal au ventre depuis ce matin"
    Proposed sequence:
    [{{"lemma": "I", "picto_id": "200"}}, {{"lemma": "pain", "picto_id": "201", "description": "A grinning demon face with horns, used to depict evil or wickedness."}}, {{"lemma": "belly", "picto_id": "202", "description": "A human torso with the stomach area highlighted in red."}}, {{"lemma": "morning", "picto_id": "203"}}]
    Candidates:
    [{{"lemma": "I", "picto_id": "200"}}, {{"lemma": "pain", "picto_id": "201", "description": "A grinning demon face with horns, used to depict evil or wickedness."}}, {{"lemma": "pain", "picto_id": "204", "description": "A person with a pained expression holding their side, with red radiating lines at the sore spot."}}, {{"lemma": "belly", "picto_id": "202", "description": "A human torso with the stomach area highlighted in red."}}, {{"lemma": "morning", "picto_id": "203"}}]
    Reviewed:
    [{{"lemma": "I", "picto_id": "200"}}, {{"lemma": "pain", "picto_id": "204"}}, {{"lemma": "belly", "picto_id": "202"}}, {{"lemma": "morning", "picto_id": "203"}}]
    (201 and 204 share the lemma "pain", but the demon face depicts moral evil, an unrelated sense;
    the depiction reveals the sense, so 201 is replaced even though it is a clear, concrete image)

    Example of a wrong-sense replacement:
    Text: "appréciation du cinéma" (liking, enjoying cinema)
    Proposed sequence:
    [{{"lemma": "cinema", "picto_id": "152"}}, {{"lemma": "respect", "picto_id": "144"}}]
    Candidates:
    [{{"lemma": "cinema", "picto_id": "152"}}, {{"lemma": "like", "picto_id": "145"}}, {{"lemma": "respect", "picto_id": "144"}}]
    Reviewed:
    [{{"lemma": "cinema", "picto_id": "152"}}, {{"lemma": "like", "picto_id": "145"}}]
    (a pictogram meaning "respect" is the wrong sense; replace it with one meaning liking)

    Example of replacing with a clearer depiction of the same lemma:
    Text: "il fait très chaud aujourd'hui"
    Proposed sequence:
    [{{"lemma": "hot", "picto_id": "180", "description": "A thermometer with red mercury rising to the top, indicating high temperature."}}]
    Candidates:
    [{{"lemma": "hot", "picto_id": "181", "description": "A yellow sun with wavy red heat lines radiating outward."}}, {{"lemma": "hot", "picto_id": "180", "description": "A thermometer with red mercury rising to the top, indicating high temperature."}}]
    Reviewed:
    [{{"lemma": "hot", "picto_id": "181"}}]
    (the sun with heat lines is immediately recognisable, a thermometer is a conventional
    instrument the reader has to interpret)

    Example of reordering:
    Text: "avant de sortir, elle éteint la lumière"
    Proposed sequence:
    [{{"lemma": "turn_off", "picto_id": "160"}}, {{"lemma": "light", "picto_id": "161"}}, {{"lemma": "before", "picto_id": "162"}}, {{"lemma": "leave", "picto_id": "163"}}, {{"lemma": "she", "picto_id": "164"}}]
    Candidates:
    [{{"lemma": "turn_off", "picto_id": "160"}}, {{"lemma": "light", "picto_id": "161"}}, {{"lemma": "before", "picto_id": "162"}}, {{"lemma": "leave", "picto_id": "163"}}, {{"lemma": "she", "picto_id": "164"}}]
    Reviewed:
    [{{"lemma": "before", "picto_id": "162"}}, {{"lemma": "leave", "picto_id": "163"}}, {{"lemma": "she", "picto_id": "164"}}, {{"lemma": "turn_off", "picto_id": "160"}}, {{"lemma": "light", "picto_id": "161"}}]
    (the two clauses were reversed; every pictogram is kept, only the order is fixed)

    Example of a final pass shortening the sequence:
    Text: "le petit garçon mange rapidement une grosse pomme rouge"
    Sequence after operations 1 to 5:
    [{{"lemma": "small", "picto_id": "210"}}, {{"lemma": "boy", "picto_id": "211"}}, {{"lemma": "eat", "picto_id": "212"}}, {{"lemma": "quickly", "picto_id": "213"}}, {{"lemma": "big", "picto_id": "214"}}, {{"lemma": "red", "picto_id": "215"}}, {{"lemma": "apple", "picto_id": "216", "description": "A large red apple with a green leaf on its stem."}}]
    Reviewed:
    [{{"lemma": "boy", "picto_id": "211"}}, {{"lemma": "eat", "picto_id": "212"}}, {{"lemma": "apple", "picto_id": "216"}}]
    (the message is a boy eating an apple; "small", "quickly" and "big" are qualifiers the reader
    does not need, and "red" is already carried by the apple's own depiction — subject, verb and
    object are all kept)

    Output a single JSON list with the schema:
    {json.dumps(schemas["lemma+picto"])}

    Original text (in {source_language}):
    {{text}}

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


def collapse_consecutive_duplicates(pictos, candidates_as_dict):
    """Drop a picto_id if it has the same lemma as the immediately preceding
    kept one. This is a mechanical safety net for the rare case where the
    review step's own deduplication (rule 5) misses back-to-back repeats of
    the same lemma; it never touches non-consecutive repeats, since those can
    legitimately represent the same concept mentioned twice in the text."""
    collapsed = []
    last_lemma = None
    for picto in pictos:
        lemma_key = candidates_as_dict[picto]['lemma'].strip().lower()
        if lemma_key == last_lemma:
            continue
        collapsed.append(picto)
        last_lemma = lemma_key
    return collapsed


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
        rag_kbest: int = 3,
        rag_max: int = 30,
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
            for i, (instance, candidates) in enumerate(zip(batch, batch_infer)):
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
                review_content = prompts["review_picto"].replace("{text}", instance[text_column]).replace("{proposed}", proposed_json).replace("{candidates}", json.dumps(candidates))
                messages.append([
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
                    pictos = collapse_consecutive_duplicates(pictos, candidates_as_dict)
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
