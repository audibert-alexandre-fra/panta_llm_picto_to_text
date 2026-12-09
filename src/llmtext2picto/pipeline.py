"""Code shared by the two text -> pictogram scripts.

`text2picto_sequential.py` and `text2picto_merged.py` run the same first steps and differ only
in how they correct the seed sequence. This module holds what they share:

1. CONCEPTS: the LLM lists (lemma, definition) concepts for the text, in English
   (prompt `concepts_for_rag`, schema `lemma+definition`);
2. RAG: the matcher retrieves the `rag_kbest` closest pictograms for each concept, deduplicated
   up to `rag_max` candidates per sentence;
3. SEED: the instance's `picto` field (a list of ARASAAC ids) is resolved with the matcher and
   is the first sequence; its ids are also injected into the candidate pool. Visual
   descriptions are attached to the candidates for the review steps.

`run()` is the command-line driver of both scripts: dataset loading, sharding, batching,
resume and parquet checkpoints. Each script gives it a `review(states)` function that turns
the seed sequence into the final one.

Not an entrypoint: run one of the two scripts from `src/llmtext2picto/`.
"""
import os
from pathlib import Path
import csv
import json
import sys
import logging
import time

from jsonschema import validate

from tqdm import tqdm
from datasets import load_dataset, Dataset, disable_progress_bar
disable_progress_bar()

from utils import read_json
from matcher import Matcher

import llm_backend

source_language = 'French'
BATCH_SIZE = 32


def setup_logger(name, log_file=None, log_level='INFO'):
    logger = logging.getLogger(name)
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
- For a polysemous word, pick the lemma and definition for the sense meant in this sentence, not other senses of the same word
- When the text names a bodily sensation, symptom or medical state (pain, heat, cold, swelling,
  itching, fatigue, ...), write the definition so it explicitly states a sensation felt by a
  person's body or a medical condition, never a generic physical, weather or object sense of the
  same word: a pictogram lexicon typically has several entries sharing one English word, one for
  each register, and only the definition tells the retrieval which one is meant.
- When a French expression names a single medical symptom or idiom, generate it as one symptom
  concept with synonym variants, not as two unrelated halves: do not additionally add the
  generic body part on its own when the symptom concept already implies it.
- A precise medical or technical term (an uncommon treatment, diagnostic procedure, or
  specialized condition) may have no exact entry in a small pictogram lexicon. When that looks
  likely, also generate its broader medical category and the relevant specialist or equipment,
  so retrieval still has a relevant candidate instead of falling back to something that only
  shares a word root or substring with the term but means something unrelated.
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
- Comment vas-tu ? => you, be (feel), how, question (not go: idiomatic sense, not travel)
- il a des sueurs nocturnes => night sweat (a bodily sensation of sweating during sleep, not
  outdoor/weather heat), sweat (the definitions must describe a body sensation, not thermal
  energy, weather or a liquid)
- elle a des douleurs articulaires => joint pain, ache (one pain symptom; do not also add a
  separate plain "joint" anatomy concept, it is already implied)
- ses pieds gonflent à cause de la chaleur => swell, oedema (a bodily accumulation of fluid under
  the skin — not "inflate/blow up", which describes forcing air into an object)

Output a single JSON list with the schema:
{json.dumps(schemas["lemma+definition"])}

Input text (in {source_language}):
''',
}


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
    kept one. This is a mechanical safety net for back-to-back repeats of the
    same lemma; it never touches non-consecutive repeats, since those can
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


def strip_descriptions(items):
    return [{'lemma': item['lemma'], 'picto_id': item['picto_id']} for item in items]


def lemma_string(items):
    return ' '.join(item['lemma'].replace(' ', '_') for item in items)


def fill_prompt(template, text, **fields):
    """One-message chat with `{text}` and each `{field}` (as JSON) filled in the template."""
    content = template.replace("{text}", text)
    for key, value in fields.items():
        content = content.replace("{" + key + "}", json.dumps(value, ensure_ascii=False))
    return [{"role": "user", "content": content}]


class Context:
    """What the review steps need: the LLM, the matcher, the visual descriptions,
    generation settings, the logger and per-step timings (seconds)."""

    def __init__(self, llm, matcher, descriptions, logger, reasoning='low'):
        self.llm, self.matcher, self.descriptions, self.logger = llm, matcher, descriptions, logger
        self.reasoning = reasoning
        self.timings = {}

    def generate(self, step, messages, schema, max_new_tokens=8192):
        """Batched, schema-constrained, temperature-0 generation; returns the responses."""
        start = time.perf_counter()
        outputs = self.llm.inference_batch(messages, schema, max_new_tokens=max_new_tokens,
                                           reasoning=self.reasoning, temperature=0.0)
        self.timings[step] = self.timings.get(step, 0.0) + time.perf_counter() - start
        return [response for _, response in outputs]


def concepts_and_seed(ctx, states, rag_kbest, rag_max, concepts_max_new_tokens=8192):
    """Steps 1-3 (CONCEPTS, RAG, SEED) for a batch of states.

    Each state is a dict with 'instance', 'id', 'text' and 'trace'. Returns the states that
    went through, with:
      'candidates': candidate pool (seed ids first, then RAG), with visual descriptions;
      'cand_dict' : picto_id -> candidate;
      'sequence'  : the seed sequence [{lemma, picto_id}].
    A state is dropped when its concepts cannot be parsed or none of its seed ids is known.
    """
    responses = ctx.generate('concepts', [
        [{"role": "user", "content": prompts["concepts_for_rag"] + s['text']}] for s in states
    ], schemas["lemma+definition"], max_new_tokens=concepts_max_new_tokens)
    kept, all_definitions = [], []
    for s, response in zip(states, responses):
        try:
            parsed = parse_json(response.strip())
            assert len(parsed) > 0
            validate(instance=parsed, schema=schemas["lemma+definition"])
            all_definitions.append([x['lemma'] + ': ' + x['definition'] for x in parsed])
            kept.append(s)
        except Exception as e:
            ctx.logger.error("Step 1 (concepts) parse error %s: %s", s['id'], e)
    if not kept:
        return []

    # RAG on the definition embeddings only (visual descriptions are never used for retrieval).
    start = time.perf_counter()
    flat_definitions = [d for defs in all_definitions for d in defs]
    flat_found = ctx.matcher.match(flat_definitions, kbest=rag_kbest)
    offset = 0
    seeded = []
    for s, defs in zip(kept, all_definitions):
        found = flat_found[offset:offset + len(defs)]
        offset += len(defs)
        seen, candidates = set(), []
        for depth in range(rag_kbest):
            for item in found:
                if item[depth]['picto_id'] not in seen:
                    candidates.append(item[depth])
                    seen.add(item[depth]['picto_id'])
                if len(candidates) >= rag_max: break
            if len(candidates) >= rag_max: break

        # SEED: the 'picto' field is the first sequence, as is; its ids lead the pool.
        resolved = ctx.matcher.lookup(s['instance'].get('picto', []))
        if not resolved:
            ctx.logger.error("Instance %s: none of the proposed picto_ids resolved in the lexicon, skipping", s['id'])
            continue
        injected = [p for p in resolved if p['picto_id'] not in seen]
        candidates = (injected + candidates)[:max(rag_max, len(injected))]
        s['candidates'] = enrich_with_descriptions(candidates, ctx.descriptions)
        s['cand_dict'] = {c['picto_id']: c for c in s['candidates']}
        s['sequence'] = strip_descriptions(resolved)
        for p in s['sequence']:
            s['cand_dict'].setdefault(p['picto_id'], p)
        s['trace']['seed'] = lemma_string(s['sequence'])
        seeded.append(s)
    ctx.timings['rag'] = ctx.timings.get('rag', 0.0) + time.perf_counter() - start
    return seeded


def run(name, review, flags,
        output_path, model, matcher_model, matcher_device, descriptions_path,
        dataset_path, dataset_split, text_column, result_column,
        rag_kbest, rag_max, batch_size, resume, num_shards, shard, save_every,
        debug, reasoning, reasoning_parser, backend, max_length, gpu_memory_utilization,
        offline, log_file, log_level, concepts_max_new_tokens=8192):
    """Command-line driver shared by both scripts (see their `main()` for the arguments).

    `review(ctx, states)` gets the seeded states of one batch and returns the states to output,
    each with its final 'sequence'. `flags` is stored in the output's 'flags' column.
    """
    logger = setup_logger(name, log_file, 'DEBUG' if debug else log_level)
    logger.info("Starting %s", name)
    logger.info("output_path=%s model=%s dataset_path=%s", output_path, model, dataset_path)

    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        model = str(Path(__file__).resolve().parent / "models" / model)
        logger.info("Running in offline mode. Loading model from %s", model)

    assert num_shards >= 1
    assert 0 <= shard < num_shards
    if num_shards > 1:
        base, ext = os.path.splitext(output_path)
        output_path = f"{base}_{shard}{ext}"

    if descriptions_path is None:
        descriptions_path = str(Path(__file__).resolve().parents[2] / 'descriptions_cleaned.json')
    if os.path.exists(descriptions_path):
        descriptions = read_descriptions(descriptions_path)
        logger.info("Loaded %d visual descriptions from %s", len(descriptions), descriptions_path)
    else:
        descriptions = {}
        logger.warning("Descriptions file not found at %s, visual review rules will not apply", descriptions_path)

    llm = llm_backend.Backend.for_name(backend, model, max_length=max_length, reasoning_parser=reasoning_parser,
                                       gpu_memory_utilization=gpu_memory_utilization)
    matcher = Matcher(matcher_model, device=matcher_device)
    logger.info("Matcher loaded from %s", matcher_model)

    if dataset_path.endswith('.parquet'):
        instances = list(Dataset.from_parquet(dataset_path))
    elif dataset_path.endswith('.json'):
        instances = read_json(dataset_path)[shard::num_shards]
    else:
        instances = list(load_dataset(dataset_path, split=dataset_split).shard(num_shards, shard))
    logger.info("Dataset loaded: %d instances", len(instances))

    # Every instance needs a seed sequence in its 'picto' field.
    with_picto = [inst for inst in instances if inst.get('picto')]
    if len(with_picto) < len(instances):
        logger.info("Skipped %d instances with empty/missing picto field", len(instances) - len(with_picto))
    instances = with_picto
    if not instances:
        logger.warning("No instances with picto field, nothing to do")
        return

    ctx = Context(llm, matcher, descriptions, logger, reasoning=reasoning)

    processed, done = [], set()
    if resume and os.path.exists(output_path):
        processed = list(Dataset.from_parquet(output_path))
        done = {instance['id'] for instance in processed}
        logger.info("Resume mode: %d already done", len(done))

    def save(processed):
        Dataset.from_list(processed).to_parquet(output_path)

    num = 0
    for start in tqdm(range(0, len(instances), batch_size)):
        batch = instances[start:start + batch_size]
        ids = [f'{dataset_path}:{dataset_split}:{start + i}' for i in range(len(batch))]
        states = [{'instance': inst, 'id': iid, 'text': inst[text_column], 'trace': {}}
                  for iid, inst in zip(ids, batch) if iid not in done]
        if not states:
            continue
        states = concepts_and_seed(ctx, states, rag_kbest, rag_max, concepts_max_new_tokens)
        if states:
            states = review(ctx, states)
        for s in states:
            out = dict(s['instance'])
            out[result_column] = [p['picto_id'] for p in s['sequence']]
            out['tokens'] = lemma_string(s['sequence'])
            out['id'] = s['id']
            out['trace'] = json.dumps(s['trace'], ensure_ascii=False)
            out['flags'] = flags
            out['classe'] = s['instance'].get('classe', 'unknown')
            logger.debug("%s -> %s", s['text'], out['tokens'])
            processed.append(out)
        num += 1
        if num % save_every == 0:
            save(processed)
            logger.info("Saved checkpoint at %d instances", len(processed))
    logger.info("Done: %d/%d successful; step timings (s): %s", len(processed), len(instances),
                json.dumps({k: round(v, 1) for k, v in ctx.timings.items()}))
    save(processed)
    llm.cleanup()
