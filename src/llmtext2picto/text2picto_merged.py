"""Text -> pictograms, merged review: REPLACE + ADD + REMOVE in one LLM call.

Translates French sentences into ARASAAC pictogram sequences for Augmentative and Alternative
Communication (AAC) by correcting a proposed (seed) sequence. Each input instance has a `text`
and a `picto` field (list of ARASAAC ids, the seed); the output adds the corrected sequence.

Pipeline:
  1. CONCEPTS  the LLM lists (lemma, definition) concepts for the text, in English;
  2. RAG       the matcher retrieves the closest pictograms of each concept;
  3. SEED      the `picto` field is the first sequence, its ids are added to the candidates;
  4. REVIEW    one LLM call works through three passes, in order, and outputs the final
               sequence: PASS 1 replace wrong-sense or poorly depicted pictograms, PASS 2 add
               the concepts the sentence cannot be understood without, PASS 3 remove the
               pictograms that carry no meaning; it uses the candidates' definitions and
               visual descriptions (`descriptions_cleaned.json`);
  5. NE...PLUS a rule-based guard: in a "ne ... plus" sentence the 'more' / '+' pictogram is
               removed and a single negation pictogram ('no') is kept.
Steps 1-3 are shared with `text2picto_sequential.py` (see `pipeline.py`).

This is the "merged" system of the paper (v4): one review call instead of three, about twice
as fast as the sequential one. Robustness: ids outside the candidate pool are dropped with a
warning, consecutive pictograms with the same lemma are collapsed, and when the review output
cannot be used the seed sequence is kept (trace 'FALLBACK') instead of dropping the instance.
The three-call variant is `text2picto_sequential.py`.

Run from `src/llmtext2picto/`:
    python text2picto_merged.py output.parquet --dataset_path input.json \
        --model openai/gpt-oss-120b

Output (parquet): the input columns plus `pictos` (final picto ids), `tokens` (their lemmas),
`id` (`dataset_path:split:index`, used by --resume), `trace` (JSON, the sequence after each
step), `flags` and `classe`.
"""
import json
import re

from jsonschema import validate

import pipeline
from pipeline import (schemas, source_language, parse_json, fill_prompt,
                      enrich_with_descriptions, collapse_consecutive_duplicates, lemma_string)


prompts = {
    "review_picto": f'''You are correcting a draft pictogram sequence for Augmentative and Alternative
Communication (AAC). The reader only sees the pictograms, in order, so the final sequence must
let them recover the meaning of the sentence on its own.

Each entry carries a `lemma` (a short, often ambiguous label), usually a `definition` (what the
pictogram means) and a `description` (what it actually shows — this is what the reader sees).

GENERAL RULES
1. The source text is always correct as written. Never reinterpret, correct, or paraphrase it.
2. Dropping a concept the message needs is a worse error than keeping one pictogram too many.
   When in doubt, keep.
3. Use only picto_ids from the draft or the candidate list.

Work through three passes, in this order, then output only the final sequence.

PASS 1 — REPLACE wrong senses or poor depictions
For each entry, decide what it renders in the sentence. Compare it with the candidates that
could render the same fragment: SEMANTIC FIT first (the `definition` must match the sense the
sentence uses), then DEPICTION (the `description` the reader recognises fastest and that could
only mean this), then CONTEXT. Replace only when another candidate is clearly better; otherwise
keep the draft entry.

PASS 2 — ADD what the sentence cannot be understood without
Check that every participant (subject, object, key persons and things), the main predicate,
and every negation, tense, question, location, direction, agent ('par') or possession marker
the text requires is present. If one is missing, insert the best candidate at its place in the
sentence order. If no candidate names it exactly, take the closest one in the same domain rather
than leaving a gap — but never one that only shares a word root or substring with it. Never add
articles, auxiliaries, copulas or empty verbs. Most drafts need nothing added.

PASS 3 — REMOVE what carries no meaning
Remove:
- articles, partitives and empty prepositions ('the', 'a', 'some', 'of', 'at_the', possessive
  'de', 'à' before an indirect object, 'de' before an infinitive);
- auxiliaries: in a compound tense the 'past' / 'future' marker already carries the tense, so an
  'have' or 'be' standing for avoir/être as auxiliary goes ("a-t-il vu" -> past, see);
- light verbs whose meaning is entirely in their complement (avoir + sensation or symptom,
  avoir faim, faire attention, il fait beau). A copula 'be' linking a subject to its attribute
  (X est Y) may stay: it tells the reader the attribute applies to the subject;
- leftovers of French question inversion: a pronoun that only repeats a subject already present
  ("le chien aboie-t-il" -> dog, bark: no 'he'), the euphonic '-t-', 'est-ce que';
- entries with no basis in the text, and qualifiers already visible in another pictogram.
Qualifiers that change the meaning are not redundant and stay: intensity ('too much', 'very'),
quantity and totality ('all', 'one', 'other', numbers), sequence ('after', 'then'), and any
adjective that tells which thing or what kind is meant.
Never remove: possessives, negation, tense and question markers, causative verbs, the agent
'par', prepositions carrying a relation ('avec', 'sans', 'dans', 'sur', 'pour', 'contre',
'entre'), the participants, or a verb that is the only predicate of its clause (aller bien,
avoir = possess). The 'question' marker always stays, at the end.

FINAL CHECK — before answering, read the final sequence as the reader would and verify:
- Negation: if the text is negative (ne ... pas / plus / jamais / rien / personne, sans, ni),
  the sequence shows it exactly once — either a negation pictogram ('no', 'no more', 'never',
  'nobody'...) or a lemma that is itself negative ('dislike', 'nothing'). Never both: 'no' +
  'dislike' means the opposite.
- "ne ... plus" is a negation exactly like "ne ... pas": it is rendered by ONE negation
  pictogram ('no') and nothing else. The 'plus' of "ne ... plus" is never a 'more', 'plus' or
  '+' pictogram: that pictogram means addition or comparison ("plus de sucre", "le plus grand")
  and only renders 'plus' when there is no 'ne'.
- Tense: 'past' or 'future' is placed directly before the verb it modifies, not in front of the
  subject; no marker for the present.
- Every participant and the object of every verb in the text is present.
- Nothing in the sequence is absent from the text.

Keep the sentence order. Never output two pictograms for the same concept.

EXAMPLE
Text: "le facteur a-t-il déposé un colis chez ta voisine ?"
Draft: [{{"lemma": "postman", "picto_id": "400"}}, {{"lemma": "have", "picto_id": "401"}}, {{"lemma": "drop", "picto_id": "402", "description": "A glass falling from a hand and breaking on the floor."}}, {{"lemma": "a", "picto_id": "403"}}, {{"lemma": "at", "picto_id": "405"}}, {{"lemma": "neighbour", "picto_id": "406"}}, {{"lemma": "question", "picto_id": "407"}}]
Candidates (abridged): [{{"lemma": "deliver", "picto_id": "408", "description": "A courier handing a box to a person at a door."}}, {{"lemma": "parcel", "picto_id": "404"}}, {{"lemma": "past", "picto_id": "409"}}, {{"lemma": "your", "picto_id": "410"}}]
Final: [{{"lemma": "postman", "picto_id": "400"}}, {{"lemma": "past", "picto_id": "409"}}, {{"lemma": "deliver", "picto_id": "408"}}, {{"lemma": "parcel", "picto_id": "404"}}, {{"lemma": "at", "picto_id": "405"}}, {{"lemma": "your", "picto_id": "410"}}, {{"lemma": "neighbour", "picto_id": "406"}}, {{"lemma": "question", "picto_id": "407"}}]
(pass 1: "drop" shows something falling, a different sense, replaced by "deliver"; pass 2: the
object "parcel", the possessive "your" and the "past" marker were missing; pass 3: the auxiliary
"have" and the article "a" go)

Output a single JSON list with the schema:
{json.dumps(schemas["lemma+picto"])}

Original text (in {source_language}):
{{text}}

Draft:
{{sequence}}

Candidates:
{{candidates}}
''',
}


# "ne ... plus" is a plain negation: its 'plus' must never surface as the additive
# 'more' / '+' pictogram, and the sentence needs exactly one negation pictogram.
NE_PLUS = re.compile(r"\bn(?:e\b|')[^.?!,;]*?\bplus\b", re.IGNORECASE)
PLUS_LEMMAS = {'more', 'plus', 'plus sign', '+'}
NEGATION_LEMMAS = {'no', 'not', 'never', 'nothing', 'nobody', 'no more', 'dislike', 'neither'}
NEGATION_PICTO = '5526'  # 'no'


def fix_ne_plus(text, sequence, matcher):
    if not NE_PLUS.search(text):
        return sequence
    positions = [i for i, p in enumerate(sequence) if p['lemma'].strip().lower() in PLUS_LEMMAS]
    if not positions:
        return sequence
    fixed = [p for i, p in enumerate(sequence) if i not in positions]
    if not any(p['lemma'].strip().lower() in NEGATION_LEMMAS for p in fixed):
        no = matcher.lookup([NEGATION_PICTO])[0]
        fixed.insert(positions[0], {'lemma': no['lemma'], 'picto_id': NEGATION_PICTO})
    return fixed


def parse_review(ctx, s, response):
    """Final picto ids of one review response; raise on unusable output."""
    parsed = parse_json(response)
    assert len(parsed) > 0
    validate(instance=parsed, schema=schemas["lemma+picto"])
    ids = [p['picto_id'] for p in parsed]
    # An id outside the pool is dropped rather than losing the whole instance
    # (it is almost always a single hallucination).
    rejected = [i for i in ids if i not in s['cand_dict']]
    if rejected:
        ctx.logger.warning("Step review %s: dropped ids not in pool %s", s['id'], rejected)
        ids = [i for i in ids if i in s['cand_dict']]
    assert ids, "review: no allowed picto"
    return collapse_consecutive_duplicates(ids, s['cand_dict'])


def review(ctx, states):
    """One REVIEW call, then the "ne ... plus" guard; the seed is kept on failure."""
    responses = ctx.generate('review', [
        fill_prompt(prompts['review_picto'], s['text'],
                    sequence=enrich_with_descriptions(s['sequence'], ctx.descriptions),
                    candidates=s['candidates'])
        for s in states], schemas["lemma+picto"])
    for s, response in zip(states, responses):
        try:
            ids = parse_review(ctx, s, response)
            s['sequence'] = [{'lemma': s['cand_dict'][i]['lemma'], 'picto_id': i} for i in ids]
            s['trace']['review'] = lemma_string(s['sequence'])
        except Exception as e:
            ctx.logger.error("Step review parse error %s: %s", s['id'], e)
            s['trace']['review'] = 'FALLBACK'
        fixed = fix_ne_plus(s['text'], s['sequence'], ctx.matcher)
        if fixed != s['sequence']:
            s['sequence'] = fixed
            s['trace']['ne_plus'] = lemma_string(fixed)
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
    """Correct the seed sequences of a dataset with one merged REVIEW call.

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
        'text2picto_merged', review,
        {'seed': True, 'review': 'merged', 'ne_plus_guard': True},
        output_path=output_path, model=model, matcher_model=matcher_model,
        matcher_device=matcher_device, descriptions_path=descriptions_path,
        dataset_path=dataset_path, dataset_split=dataset_split, text_column=text_column,
        result_column=result_column, rag_kbest=rag_kbest, rag_max=rag_max,
        batch_size=batch_size, resume=resume, num_shards=num_shards, shard=shard,
        save_every=save_every, debug=debug, reasoning=reasoning,
        reasoning_parser=reasoning_parser, backend=backend, max_length=max_length,
        gpu_memory_utilization=gpu_memory_utilization, offline=offline, log_file=log_file,
        log_level=log_level)


if __name__ == '__main__':
    from fire import Fire
    Fire(main)
