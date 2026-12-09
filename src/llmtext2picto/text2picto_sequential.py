"""Text -> pictograms, sequential review: REPLACE -> ADD -> REMOVE (3 LLM review calls).

Translates French sentences into ARASAAC pictogram sequences for Augmentative and Alternative
Communication (AAC) by correcting a proposed (seed) sequence. Each input instance has a `text`
and a `picto` field (list of ARASAAC ids, the seed); the output adds the corrected sequence.

Pipeline:
  1. CONCEPTS  the LLM lists (lemma, definition) concepts for the text, in English;
  2. RAG       the matcher retrieves the closest pictograms of each concept;
  3. SEED      the `picto` field is the first sequence, its ids are added to the candidates;
  4. REPLACE   LLM call 1: swap wrong-sense or poorly depicted pictograms for candidates,
               using their definitions and visual descriptions (`descriptions_cleaned.json`);
  5. ADD       LLM call 2: insert the concepts the sentence cannot be understood without;
  6. REMOVE    LLM call 3: drop pictograms that carry no meaning (articles, auxiliaries...);
               only ids of its input sequence are allowed.
Steps 1-3 are shared with `text2picto_merged.py` (see `pipeline.py`).

This is the "sequential" system of the paper (one LLM call per operation). It reproduces the
original seeded pipeline (commit 58fab6b): an instance whose REPLACE, ADD or REMOVE output
cannot be parsed, or uses an id outside its allowed pool, is dropped from the output; there is
no "ne ... plus" post-processing. The single-call variant is `text2picto_merged.py`.

Run from `src/llmtext2picto/`:
    python text2picto_sequential.py output.parquet --dataset_path input.json \
        --model openai/gpt-oss-120b

Output (parquet): the input columns plus `pictos` (final picto ids), `tokens` (their lemmas),
`id` (`dataset_path:split:index`, used by --resume), `trace` (JSON, the sequence after each
step), `flags` and `classe`.
"""
import json

from jsonschema import validate

import pipeline
from pipeline import (schemas, source_language, parse_json, fill_prompt, strip_descriptions,
                      enrich_with_descriptions, collapse_consecutive_duplicates, lemma_string)


prompts = {
    "replace_picto": f'''You are correcting a first-draft pictogram sequence for Augmentative and Alternative
Communication (AAC), one operation at a time. This is step 1 of 3: REPLACE.
GENERAL RULES:
1. The source text is always correct as written. Never reinterpret,
   correct, or paraphrase it before analysing the sequence. If a word
   seems unusual, treat it as intentional and work from its literal meaning.

REPLACE RULES
1. Determine what the entry is meant to render in the source sentence. The `lemma` gives a first orientation, but the sentence is decisive: the same lemma can surface in several senses, and the surrounding context pins down which one. Where no candidate matches the lemma exactly, do not discard candidates on that basis alone — one whose `definition` fits the intended sense is a valid alternative.
2. From the candidate list, select the three entries that could plausibly render that fragment. Judge by `definition`, not by `lemma`: a superficially unrelated lemma may carry precisely the right sense, while a matching lemma may not. The proposed entry is always among the three you compare.
3. Choose between them on three grounds, in this order:
   - SEMANTIC FIT — does the `definition` match the sense the sentence uses? A definition that names a different sense disqualifies the entry, however well it is drawn.
   - DEPICTION — among entries whose definitions fit, does the `description` show something a reader would recognise quickly? Prefer a concrete, recognisable scene over an abstract symbol, and a depiction that could only mean this over one that could mean several things.
   - CONTEXT — does the depiction fit the situation the rest of the sentence describes?
   Do not reason on `lemma` at this stage — it plays no role in choosing between candidates.

4. Take whichever entry wins this comparison. If that is the proposed one, keep it unchanged. Only make a replacement when the alternative is a clearly better or more natural representation of the intended meaning.

Never output two pictograms for the same lemma.

EXAMPLES

Wrong sense revealed by the depiction:
Text: "j'ai mal au ventre depuis ce matin"
Proposed sequence:
[{{"lemma": "I", "picto_id": "200"}}, {{"lemma": "have", "picto_id": "205", "description": "An open hand holding a small object in its palm."}}, {{"lemma": "pain", "picto_id": "201", "description": "A grinning demon face with horns, used to depict evil or wickedness."}}, {{"lemma": "belly", "picto_id": "202", "description": "A human torso with the stomach area highlighted in red."}}, {{"lemma": "morning", "picto_id": "203"}}]
Candidates:
[{{"lemma": "I", "picto_id": "200"}}, {{"lemma": "have", "picto_id": "205", "description": "An open hand holding a small object in its palm."}}, {{"lemma": "pain", "picto_id": "201", "description": "A grinning demon face with horns, used to depict evil or wickedness."}}, {{"lemma": "pain", "picto_id": "204", "description": "A person with a pained expression holding their side, with red radiating lines at the sore spot."}}, {{"lemma": "belly", "picto_id": "202", "description": "A human torso with the stomach area highlighted in red."}}, {{"lemma": "morning", "picto_id": "203"}}]
Replaced:
[{{"lemma": "I", "picto_id": "200"}}, {{"lemma": "have", "picto_id": "205"}}, {{"lemma": "pain", "picto_id": "204"}}, {{"lemma": "belly", "picto_id": "202"}}, {{"lemma": "morning", "picto_id": "203"}}]
(201 and 204 share the lemma "pain", but a demon face depicts moral evil, an unrelated sense,
so 201 is replaced by 204; "have" is left unchanged, removing it is a later step's job)

Same lemma, clearer depiction:
Text: "il fait très chaud aujourd'hui"
Proposed sequence:
[{{"lemma": "make", "picto_id": "182"}}, {{"lemma": "hot", "picto_id": "180", "description": "A thermometer with red mercury rising to the top, indicating high temperature."}}]
Candidates:
[{{"lemma": "make", "picto_id": "182"}}, {{"lemma": "hot", "picto_id": "181", "description": "A yellow sun with wavy red heat lines radiating outward."}}, {{"lemma": "hot", "picto_id": "180", "description": "A thermometer with red mercury rising to the top, indicating high temperature."}}]
Replaced:
[{{"lemma": "make", "picto_id": "182"}}, {{"lemma": "hot", "picto_id": "181"}}]
(the sun with heat lines is immediately recognisable, a thermometer is a conventional
instrument the reader has to interpret; "make" is left unchanged)

Output a single JSON list, with the proposed sequencz in the same order, using the schema:
{json.dumps(schemas["lemma+picto"])}

Original text (in {source_language}):
{{text}}

Proposed sequence:
{{proposed}}

Candidates:
{{candidates}}
''',

    "add_picto": f'''You are correcting a pictogram sequence for Augmentative and Alternative Communication
(AAC), one operation at a time. This is step 2 of 3: ADD.

GENERAL RULES:
1. The source text is always correct as written. Never reinterpret,
   correct, or paraphrase it before analysing the sequence. If a word
   seems unusual, treat it as intentional and work from its literal meaning.

Add what is missing. Never remove or replace a pictogram that is already in the sequence below
— every one of them must appear in your output, in the same order. Removing what is superfluous
is the next step's job, not yours: a sequence that is still too long when you are done is
expected.

HOW PICTOGRAM TRANSCRIPTION WORKS

A pictogram sequence is not a word-for-word rendering of the sentence. It carries the message
with as few pictograms as the meaning allows: determiners, articles, partitives, auxiliaries,
copulas and purely grammatical prepositions are never represented. Do not walk through the
French sentence word by word looking for what is absent — add only a content concept the reader
would need and that no pictogram in the sequence already carries.

WHAT EACH FIELD TELLS YOU

Each entry carries a `lemma`, and most carry a `definition` and a `description`.

- `lemma` is a short label. It is often ambiguous on its own and never enough to decide.
- `definition` states what the pictogram means. Use it to judge semantic fit: whether this
  sense of the lemma is the sense the sentence uses.
- `description` states what the pictogram shows. Use it to judge how a reader will actually
  read the pictogram, and to tell apart two entries whose definitions look equally plausible.

Read the definition first, then the description. A pictogram whose definition does not match
the sentence is the wrong pictogram however well it is drawn; among pictograms whose
definitions fit, the description decides.

Never use a definition or a description to invent concepts or attributes the text does not
state.

ADD RULES

Read the sequence against the source text and check that nothing the sentence cannot be
understood without is absent: an argument of the main predicate, the main verb, or a tense,
negation or question marker the text requires. Add from the candidates what is missing.
Never add a determiner, an article, a partitive, an auxiliary, a copula or a purely grammatical
preposition — these are never part of a pictogram sequence. Never add a semantically empty verb
to fill what looks like a missing predicate: in "avez-vous froid" what is predicated is the
state itself, not the verb.
Most sequences need nothing added. Returning the sequence exactly as given is the expected
outcome, not a failure. Only when a concept the sentence cannot be understood without is
genuinely absent, and no candidate names it exactly, take a candidate rather than leaving a
gap: a sequence missing its object says nothing at all, while an approximate pictogram in the
right domain still tells the reader what the sentence is about. Choose in two steps: read the
definitions to find which candidates come closest to the missing meaning, then among those take
the one whose description best shows the situation the sentence describes. Use exactly one
pictogram — never string several together to build up a concept, and never add an empty verb.

EXAMPLES

A missing concept restored:
Text: "elle a oublié son parapluie dans le train"
Sequence:
[{{"lemma": "she", "picto_id": "260"}}, {{"lemma": "past", "picto_id": "261"}}, {{"lemma": "forget", "picto_id": "262"}}, {{"lemma": "in", "picto_id": "265"}}, {{"lemma": "train", "picto_id": "266"}}]
Candidates:
[{{"lemma": "she", "picto_id": "260"}}, {{"lemma": "past", "picto_id": "261"}}, {{"lemma": "forget", "picto_id": "262"}}, {{"lemma": "umbrella", "picto_id": "263"}}, {{"lemma": "in", "picto_id": "265"}}, {{"lemma": "train", "picto_id": "266"}}]
Final:
[{{"lemma": "she", "picto_id": "260"}}, {{"lemma": "past", "picto_id": "261"}}, {{"lemma": "forget", "picto_id": "262"}}, {{"lemma": "umbrella", "picto_id": "263"}}, {{"lemma": "in", "picto_id": "265"}}, {{"lemma": "train", "picto_id": "266"}}]
(the object of the verb was missing; "umbrella" is added right after the verb, not appended at
the end)

Output a single JSON list with the schema:
{json.dumps(schemas["lemma+picto"])}

Original text (in {source_language}):
{{text}}

Sequence:
{{sequence}}

Candidates:
{{candidates}}
''',

    "remove_picto": f'''You are correcting a pictogram sequence for Augmentative and Alternative Communication
(AAC), one operation at a time. This is step 3 of 3: REMOVE, the final step. Output the
complete, final sequence.

Remove any pictogram from the sequence that is not needed to convey the message. Never add,
replace or reorder anything: every pictogram you keep must reappear in your output, unchanged,
in its original relative order, using only picto_ids already present in the sequence below. You
may not introduce any picto_id that is not already in the sequence.

REMOVE RULES

Remove a pictogram when:
a) it is an article, an auxiliary, a repeated marker, or a purely grammatical preposition
   carrying no meaning on its own ('de' in possession, 'à' before an indirect object).
    Never assume a preposition is redundant based only on its form; check whether removing it changes the meaning or grammatical role of its complement
    Be especially careful with "et", "ou", "mais", "par", "sans", "avec", "contre", "entre", "dans" and "à": never remove them unless you have verified that their removal does not change the meaning or grammatical structure.
   Possessives (mon, ton, son, notre, votre) are NOT in this category: they identify whose
   thing is meant and are always kept.
b) it is a verb carrying no meaning of its own, its sense being entirely in its complement.
   This covers copulas (le chat EST dans la boîte), auxiliaries, impersonal expressions (il
   FAIT chaud), and light-verb constructions (AVOIR faim, FAIRE attention, PRENDRE une
   décision). Three exceptions — keep the verb: when it states actual possession (as-tu un stylo), when it
   is causative (faire tomber, faire pleurer), and when removing it would leave the clause with
   no complement at all (tout VA bien). A complement that is present is never a reason to keep
   the verb: in "avez-vous froid" the state "cold" remains, so "have" goes; in "êtes-vous
   diabétique" the state "diabetes" remains, so "be" goes.
c) it has no basis in the text — it corresponds to no word, concept or entity actually
   mentioned. Never keep one because it merely fits the general topic.
d) its depiction would confuse or mislead the reader, and the concept is not essential.
e) the reader would still recover the message without it. Intensifiers, redundant
   qualifiers, and attributes already visible in another pictogram's depiction go here.
Never remove: the arguments of the main predicate (subject, object, key participants), the main
verb unless it falls under b) above, negation, tense and question markers, or anything encoding
location, direction or containment. The question marker is never redundant and should always be at the end, the best question lemma is "question": keep it even when
the sentence already contains an interrogative word. Dropping a concept is a worse error than
keeping one pictogram too many. When in doubt, keep it.

EXAMPLES

Shortening to the message:
Text: "le petit garçon mange rapidement une grosse pomme rouge"
Sequence:
[{{"lemma": "small", "picto_id": "210"}}, {{"lemma": "boy", "picto_id": "211"}}, {{"lemma": "eat", "picto_id": "212"}}, {{"lemma": "quickly", "picto_id": "213"}}, {{"lemma": "big", "picto_id": "214"}}, {{"lemma": "red", "picto_id": "215"}}, {{"lemma": "apple", "picto_id": "216"}}]
Kept:
[{{"lemma": "boy", "picto_id": "211"}}, {{"lemma": "eat", "picto_id": "212"}}, {{"lemma": "apple", "picto_id": "216"}}]
(the message is a boy eating an apple; "small", "quickly" and "big" are qualifiers the reader
does not need, and "red" is already carried by the apple's own depiction)

A light verb that must be kept:
Text: "le vent a fait tomber les outils"
Sequence:
[{{"lemma": "wind", "picto_id": "240"}}, {{"lemma": "past", "picto_id": "241"}}, {{"lemma": "make", "picto_id": "242"}}, {{"lemma": "fall", "picto_id": "243"}}, {{"lemma": "tool", "picto_id": "244"}}]
Kept:
[{{"lemma": "wind", "picto_id": "240"}}, {{"lemma": "past", "picto_id": "241"}}, {{"lemma": "make", "picto_id": "242"}}, {{"lemma": "fall", "picto_id": "243"}}, {{"lemma": "tool", "picto_id": "244"}}]
(here "faire" is causative — the wind caused the falling, it did not fall itself — so "make"
is kept; a causative verb carries the action and is never removed)

Collapsing a symptom split into two redundant pictograms:
Text: "as-tu des douleurs articulaires ?"
Sequence:
[{{"lemma": "you", "picto_id": "220"}}, {{"lemma": "have", "picto_id": "221"}}, {{"lemma": "joint pain", "picto_id": "222"}}, {{"lemma": "joint", "picto_id": "223"}}, {{"lemma": "question", "picto_id": "224"}}]
Kept:
[{{"lemma": "you", "picto_id": "220"}}, {{"lemma": "joint pain", "picto_id": "222"}}, {{"lemma": "question", "picto_id": "224"}}]
("joint pain" already depicts the joint; "joint" on its own adds nothing the reader does not
already get from "joint pain", so it falls under e); "have" is a light verb whose state — the
pain — remains, so it falls under b) exactly like "avez-vous froid")

A light verb kept by mistake:
Text: "as-tu des sueurs nocturnes ?"
Sequence:
[{{"lemma": "you", "picto_id": "230"}}, {{"lemma": "have", "picto_id": "231"}}, {{"lemma": "night sweat", "picto_id": "232"}}, {{"lemma": "question", "picto_id": "233"}}]
Kept:
[{{"lemma": "you", "picto_id": "230"}}, {{"lemma": "night sweat", "picto_id": "232"}}, {{"lemma": "question", "picto_id": "233"}}]
("avoir des sueurs nocturnes" is a light-verb construction like "avoir froid": the state "night
sweat" remains on its own, so "have" goes)

Output a single JSON list containing only the pictograms to KEEP, in their original order,
using the schema:
{json.dumps(schemas["lemma+picto"])}

Original text (in {source_language}):
{{text}}

Sequence:
{{sequence}}
''',
}


def replace_step(s, response):
    parsed = parse_json(response)
    validate(instance=parsed, schema=schemas["lemma+picto"])
    pictos = strip_descriptions(parsed)
    assert all(p['picto_id'] in s['cand_dict'] for p in pictos), "picto not found in candidates"
    return pictos


def add_step(s, response):
    parsed = parse_json(response)
    assert len(parsed) > 0
    validate(instance=parsed, schema=schemas["lemma+picto"])
    cand_dict = dict(s['cand_dict'])
    for p in s['sequence']:
        cand_dict.setdefault(p['picto_id'], p)
    pictos = [x['picto_id'] for x in parsed]
    assert all(picto in cand_dict for picto in pictos), "picto not found"
    pictos = collapse_consecutive_duplicates(pictos, cand_dict)
    return [{'lemma': cand_dict[p]['lemma'], 'picto_id': p} for p in pictos]


def remove_step(s, response):
    parsed = parse_json(response)
    assert len(parsed) > 0
    validate(instance=parsed, schema=schemas["lemma+picto"])
    input_dict = {p['picto_id']: p for p in s['sequence']}
    pictos = [p['picto_id'] for p in parsed]
    assert all(p in input_dict for p in pictos), "REMOVE introduced a new picto_id"
    return [{'lemma': input_dict[p]['lemma'], 'picto_id': p} for p in pictos]


STEPS = [
    # (name, prompt, prompt fields, parser)
    ('replace', 'replace_picto',
     lambda ctx, s: {'proposed': enrich_with_descriptions(s['sequence'], ctx.descriptions),
                     'candidates': s['candidates']},
     replace_step),
    ('add', 'add_picto',
     lambda ctx, s: {'sequence': s['sequence'], 'candidates': s['candidates']},
     add_step),
    ('remove', 'remove_picto',
     lambda ctx, s: {'sequence': s['sequence']},
     remove_step),
]


def review(ctx, states):
    """REPLACE, ADD then REMOVE; an instance failing one step is dropped."""
    for step, prompt_name, fields, parse in STEPS:
        if not states:
            break
        responses = ctx.generate(step, [fill_prompt(prompts[prompt_name], s['text'], **fields(ctx, s))
                                        for s in states], schemas["lemma+picto"])
        kept = []
        for s, response in zip(states, responses):
            try:
                s['sequence'] = parse(s, response)
            except Exception as e:
                ctx.logger.error("Step %s parse error %s: %s", step, s['id'], e)
                continue
            s['trace'][step] = lemma_string(s['sequence'])
            kept.append(s)
        states = kept
    return states


def main(
        output_path: str,
        model: str = 'openai/gpt-oss-120b',
        matcher_model: str = 'matcher.pt',
        matcher_device: str = 'cpu',
        descriptions_path: str = None,
        dataset_path: str = 'Propicto/propicto-commonvoice',
        dataset_split: str = 'train',
        text_column: str = 'text',
        result_column: str = 'pictos',
        rag_kbest: int = 5,
        rag_max: int = 100,
        batch_size: int = pipeline.BATCH_SIZE,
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
    """Correct the seed sequences of a dataset with REPLACE -> ADD -> REMOVE.

    Args:
        output_path: parquet output file (suffixed with `_<shard>` when num_shards > 1).
        model: huggingface id of the LLM (or a directory under `models/` with --offline).
        matcher_model: matcher embeddings (`matcher.pt`, see matcher.py).
        matcher_device: device of the matcher; 'cpu' keeps the GPU for the LLM.
        descriptions_path: visual descriptions, JSON {picto_id: description} or TSV;
            defaults to `descriptions_cleaned.json` at the repo root.
        dataset_path: `.json` or `.parquet` file, or huggingface dataset id; instances need
            the text column and a `picto` list of seed ids.
        dataset_split: split of a huggingface dataset (also part of the instance ids).
        text_column: column holding the sentence.
        result_column: column receiving the final picto ids.
        rag_kbest: pictograms retrieved per concept.
        rag_max: maximum candidates per sentence.
        batch_size: sentences per LLM batch.
        resume: skip the instance ids already in output_path.
        num_shards, shard: process the shard-th of num_shards subsets.
        save_every: write a checkpoint every n batches.
        debug: log at DEBUG level (one line per sentence).
        reasoning: reasoning effort ('low', 'medium', 'high') for models that support it.
        reasoning_parser: chat/reasoning format of the model ('gpt-oss', 'chatml', 'gemma4').
        backend: 'vllm' (fastest), 'transformers' or 'llama-cpp' (not functional).
        max_length: maximum context length of the LLM.
        gpu_memory_utilization: vllm GPU memory fraction.
        offline: set HF_HUB_OFFLINE=1 and load the model from `models/<model>`.
        log_file: also write the log to this file.
        log_level: logging level.
    """
    pipeline.run(
        'text2picto_sequential', review,
        {'seed': True, 'review': 'sequential', 'ne_plus_guard': False},
        output_path=output_path, model=model, matcher_model=matcher_model,
        matcher_device=matcher_device, descriptions_path=descriptions_path,
        dataset_path=dataset_path, dataset_split=dataset_split, text_column=text_column,
        result_column=result_column, rag_kbest=rag_kbest, rag_max=rag_max,
        batch_size=batch_size, resume=resume, num_shards=num_shards, shard=shard,
        save_every=save_every, debug=debug, reasoning=reasoning,
        reasoning_parser=reasoning_parser, backend=backend, max_length=max_length,
        gpu_memory_utilization=gpu_memory_utilization, offline=offline, log_file=log_file,
        log_level=log_level,
        # the original pipeline generated the concepts with the backend default (4096)
        concepts_max_new_tokens=4096)


if __name__ == '__main__':
    from fire import Fire
    Fire(main)
