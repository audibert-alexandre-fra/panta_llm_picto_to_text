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
    logger = logging.getLogger('llm_text2picto_review_visual_sequential_v2')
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

    "draft_picto": f'''You are building the first draft of a pictogram sequence for Augmentative and
Alternative Communication (AAC). This draft only has to cover the text; it is not the final
sequence. Later steps (REPLACE, ADD, REMOVE) will fix wrong senses and trim what is not needed,
so do not try to select the final, minimal sequence here.

RULES

1. Go through the source text left to right. For every word or short expression it contains —
   content words as well as determiners, auxiliaries, prepositions, possessives, negation and
   question markers — pick from the candidates below the one whose `lemma` corresponds to it.
2. Only the `lemma` field is available at this stage: judge purely by it. You do not have
   definitions or images yet; a later step will correct the sense if the lemma you picked turns
   out to carry the wrong meaning.
3. Stay close to a word-for-word rendering of the text. Being verbose — one entry per word,
   including determiners, auxiliaries and prepositions — is expected and preferred over
   compressing or skipping words. Do not drop anything because it looks grammatical or
   uninformative: that trimming is a later step's job, not yours.
4. Keep the pictograms in the same order as the words they render.
5. Represent tense as an explicit time marker (past, future, ...) placed before the verb in its
   base form; do not add a marker for the present tense. Never pick a candidate whose lemma is a
   conjugated or inflected verb form.
6. If the text is a question, end the sequence with an explicit 'question' marker.
7. If several candidates share the same lemma, pick any one of them.
8. If no candidate lemma corresponds to a word, skip that word rather than inventing or
   approximating a picto_id: only use picto_ids that appear in the candidate list below.
9. Never output two entries in a row for the same word.

Examples:
Text: "j'ai mangé une pomme"
Draft: [{{"lemma": "I", "picto_id": "100"}}, {{"lemma": "past", "picto_id": "101"}}, {{"lemma": "eat", "picto_id": "102"}}, {{"lemma": "apple", "picto_id": "103"}}]
(the auxiliary "ai" is not kept as such, it is absorbed by the "past" marker before the verb; no
determiner candidate is picked for "une" since it carries no meaning of its own — but if a
candidate for "you" or "the" existed and mapped to another word in the sentence it would still be
used elsewhere)

Text: "Tu manges une pomme rouge ?"
Draft: [{{"lemma": "you", "picto_id": "104"}}, {{"lemma": "eat", "picto_id": "105"}}, {{"lemma": "apple", "picto_id": "103"}}, {{"lemma": "red", "picto_id": "106"}}, {{"lemma": "question", "picto_id": "107"}}]

Output a single JSON list, using only picto_ids from the candidate list, with the schema:
{json.dumps(schemas["lemma+picto"])}

Original text (in {source_language}):
{{text}}

Candidates:
{{candidates}}
''',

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
    ADD step's own dedup misses back-to-back repeats of the same
    lemma; it never touches non-consecutive repeats, since those can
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
        rag_max: int = 100,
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
    logger.info("Starting llm_text2picto_review_visual_sequential_v2")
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

    if not instances:
        logger.warning("No instances, nothing to do")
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
    for batch_id, progress_batch in enumerate(progress_bar):
        instance_ids = [f'{dataset_path}:{dataset_split}:{batch_id * BATCH_SIZE + i}' for i, _ in enumerate(progress_batch)]
        batch = [(iid, b) for iid, b in zip(instance_ids, progress_batch) if iid not in done]
        if not batch: continue
        instance_ids, batch = zip(*batch)
        instance_ids, batch = list(instance_ids), list(batch)

        try:
            # Step 1: generate concept candidates (lemma + definition)
            messages = [
                [{
                "role": "user",
                "content": prompts["concepts_for_rag"] + instance[text_column],
            }] for instance in batch
            ]

            responses = [r[1] for r in llm.inference_batch(messages, schemas["lemma+definition"], reasoning=reasoning, temperature=0.0)]
            all_definitions = []
            valid_batch = []
            valid_instance_ids = []
            for instance, instance_id, response in zip(batch, instance_ids, responses):
                try:
                    response = response.strip()
                    parsed = parse_json(response)
                    assert len(parsed) > 0
                    validate(instance=parsed, schema=schemas["lemma+definition"])
                    all_definitions.append([x['lemma'] + ': ' + x['definition'] for x in parsed])
                    logger.debug("Instance %s CONCEPTS: %s", instance_id, all_definitions[-1])
                    valid_batch.append(instance)
                    valid_instance_ids.append(instance_id)
                except Exception as e:
                    logger.error("Step 1 (concepts) parse error %s: %s", instance_id, e)

            batch, instance_ids = valid_batch, valid_instance_ids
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
            batch_candidates = []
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
                batch_candidates.append(candidates)

            # Inject the picto_ids of a precomputed sequence (if the instance carries a
            # 'picto' field) into the candidate pool, so DRAFT/REPLACE/ADD can pick them —
            # this only widens the retrieval pool, it never seeds the DRAFT's starting
            # sequence, which is always built from scratch in the step below.
            for i, instance in enumerate(batch):
                proposed_ids = instance.get('picto', [])
                if not proposed_ids:
                    continue
                resolved = matcher.lookup(proposed_ids)
                candidates = batch_candidates[i]
                seen = {c['picto_id'] for c in candidates}
                injected = [p for p in resolved if p['picto_id'] not in seen]
                if not injected:
                    continue
                candidates = injected + candidates
                if len(candidates) > rag_max:
                    candidates = candidates[:rag_max]
                batch_candidates[i] = candidates
                logger.debug("Instance %s: injected %d precomputed picto(s) into candidate pool",
                             instance_ids[i], len(injected))

            candidates_as_dict = [{c['picto_id']: c for c in candidates} for candidates in batch_candidates]

            # Step 2.5: DRAFT — build the first, verbose, near word-for-word proposal
            # directly from the RAG candidates, using only their `lemma` field (no
            # definition/description available yet: sense disambiguation is REPLACE's job).
            messages = [
                [{"role": "user", "content": prompts["draft_picto"]
                    .replace("{text}", instance[text_column])
                    .replace("{candidates}", json.dumps(strip_descriptions(candidates), ensure_ascii=False))}]
                for instance, candidates in zip(batch, batch_candidates)
            ]
            outputs = llm.inference_batch(messages, schemas["lemma+picto"], max_new_tokens=8192, reasoning=reasoning, temperature=0.0)

            draft_batch, draft_ids, draft_candidates, draft_result = [], [], [], []
            for instance, instance_id, candidates, cand_dict, (reasoning_text, response) in zip(
                    batch, instance_ids, batch_candidates, candidates_as_dict, outputs):
                logger.debug("Instance %s DRAFT reasoning:\n%s", instance_id, reasoning_text)
                log('draft', instance_id, response)
                try:
                    parsed = parse_json(response)
                    assert len(parsed) > 0
                    validate(instance=parsed, schema=schemas["lemma+picto"])
                    pictos = strip_descriptions(parsed)
                    assert all(p['picto_id'] in cand_dict for p in pictos), "picto not found in candidates"
                    logger.info("Instance %s DRAFT: %d pictograms -> %s",
                                instance_id, len(pictos), lemma_string(pictos))
                    draft_batch.append(instance)
                    draft_ids.append(instance_id)
                    draft_candidates.append(candidates)
                    draft_result.append(pictos)
                except Exception as e:
                    logger.error("Step 2 (DRAFT) parse error %s: %s", instance_id, e)

            if not draft_batch:
                logger.warning("All instances in batch %d failed DRAFT, skipping", batch_id)
                continue

            # Attach visual descriptions now that the draft picked concrete picto_ids —
            # REPLACE and ADD need them, DRAFT deliberately did not have them.
            batch = draft_batch
            instance_ids = draft_ids
            batch_candidates = [enrich_with_descriptions(c, descriptions) for c in draft_candidates]
            batch_proposed = [enrich_with_descriptions(p, descriptions) for p in draft_result]
            candidates_as_dict = [{c['picto_id']: c for c in candidates} for candidates in batch_candidates]

            for instance_id, proposed in zip(instance_ids, batch_proposed):
                logger.debug("Instance %s: proposed=%s", instance_id, lemma_string(proposed))

            # Step 3a: REPLACE — swap wrong-sense or poorly-depicted pictograms only.
            messages = [
                [{"role": "user", "content": prompts["replace_picto"]
                    .replace("{text}", instance[text_column])
                    .replace("{proposed}", json.dumps(proposed, ensure_ascii=False))
                    .replace("{candidates}", json.dumps(candidates, ensure_ascii=False))}]
                for instance, proposed, candidates in zip(batch, batch_proposed, batch_candidates)
            ]
            outputs = llm.inference_batch(messages, schemas["lemma+picto"], max_new_tokens=8192, reasoning=reasoning, temperature=0.0)

            replace_batch, replace_ids, replace_candidates, replace_result = [], [], [], []
            for instance, instance_id, proposed, candidates, cand_dict, (reasoning_text, response) in zip(
                    batch, instance_ids, batch_proposed, batch_candidates, candidates_as_dict, outputs):
                logger.debug("Instance %s REPLACE reasoning:\n%s", instance_id, reasoning_text)
                log('replace', instance_id, response)
                try:
                    parsed = parse_json(response)
                    validate(instance=parsed, schema=schemas["lemma+picto"])
                    pictos = strip_descriptions(parsed)
                    assert all(p['picto_id'] in cand_dict for p in pictos), "picto not found in candidates"
                    changed = sum(1 for before, after in zip(proposed, pictos) if before['picto_id'] != after['picto_id'])
                    logger.info("Instance %s REPLACE: %d/%d replaced -> %s",
                                instance_id, changed, len(pictos), lemma_string(pictos))
                    replace_batch.append(instance)
                    replace_ids.append(instance_id)
                    replace_candidates.append(candidates)
                    replace_result.append(pictos)
                except Exception as e:
                    logger.error("Step 3a (REPLACE) parse error %s: %s", instance_id, e)

            if not replace_batch:
                logger.warning("All instances in batch %d failed REPLACE, skipping", batch_id)
                continue

            # Step 3b: ADD — fill genuine gaps.
            messages = [
                [{"role": "user", "content": prompts["add_picto"]
                    .replace("{text}", instance[text_column])
                    .replace("{sequence}", json.dumps(sequence, ensure_ascii=False))
                    .replace("{candidates}", json.dumps(candidates, ensure_ascii=False))}]
                for instance, sequence, candidates in zip(replace_batch, replace_result, replace_candidates)
            ]
            outputs = llm.inference_batch(messages, schemas["lemma+picto"], max_new_tokens=8192, reasoning=reasoning, temperature=0.0)

            add_batch, add_ids, add_result = [], [], []
            for instance, instance_id, sequence, candidates, (reasoning_text, response) in zip(
                    replace_batch, replace_ids, replace_result, replace_candidates, outputs):
                cand_dict = {c['picto_id']: c for c in candidates}
                for p in sequence:
                    cand_dict.setdefault(p['picto_id'], p)
                logger.debug("Instance %s ADD reasoning:\n%s", instance_id, reasoning_text)
                log('add', instance_id, response)
                try:
                    parsed = parse_json(response)
                    assert len(parsed) > 0
                    validate(instance=parsed, schema=schemas["lemma+picto"])
                    pictos = [x['picto_id'] for x in parsed]
                    assert all(picto in cand_dict for picto in pictos), "picto not found"
                    pictos = collapse_consecutive_duplicates(pictos, cand_dict)
                    added = set(pictos) - {p['picto_id'] for p in sequence}
                    logger.info("Instance %s ADD: %d -> %d (added: %s) -> %s",
                                instance_id, len(sequence), len(pictos),
                                lemma_string([cand_dict[p] for p in added]),
                                ' '.join(cand_dict[p]['lemma'].replace(' ', '_') for p in pictos))
                    add_batch.append(instance)
                    add_ids.append(instance_id)
                    add_result.append([{'lemma': cand_dict[p]['lemma'], 'picto_id': p} for p in pictos])
                except Exception as e:
                    logger.error("Step 3b (ADD) parse error %s: %s", instance_id, e)

            if not add_batch:
                logger.warning("All instances in batch %d failed ADD, skipping", batch_id)
                continue

            # Step 3c: REMOVE — drop unneeded pictograms; final output.
            messages = [
                [{"role": "user", "content": prompts["remove_picto"]
                    .replace("{text}", instance[text_column])
                    .replace("{sequence}", json.dumps(sequence, ensure_ascii=False))}]
                for instance, sequence in zip(add_batch, add_result)
            ]
            outputs = llm.inference_batch(messages, schemas["lemma+picto"], max_new_tokens=8192, reasoning=reasoning, temperature=0.0)

            for instance, instance_id, sequence, (reasoning_text, response) in zip(
                    add_batch, add_ids, add_result, outputs):
                cand_dict = {p['picto_id']: p for p in sequence}
                logger.debug("Instance %s REMOVE reasoning:\n%s", instance_id, reasoning_text)
                log('remove', instance_id, response)
                try:
                    parsed = parse_json(response)
                    assert len(parsed) > 0
                    validate(instance=parsed, schema=schemas["lemma+picto"])
                    pictos = strip_descriptions(parsed)
                    input_ids = {p['picto_id'] for p in sequence}
                    assert all(p['picto_id'] in input_ids for p in pictos), "REMOVE introduced a new picto_id"
                    removed = [p for p in sequence if p['picto_id'] not in {x['picto_id'] for x in pictos}]
                    logger.info("Instance %s REMOVE: kept %d/%d (removed: %s) -> %s",
                                instance_id, len(pictos), len(sequence), lemma_string(removed), lemma_string(pictos))
                    pictos_ids = [p['picto_id'] for p in pictos]
                    tokens = [cand_dict[x]['lemma'].replace(' ', '_') for x in pictos_ids]
                    out = instance.copy()
                    out[result_column] = pictos_ids
                    out['tokens'] = ' '.join(tokens)
                    out['id'] = instance_id
                    out['flags'] = {'do_rag': True, 'visual_review': True, 'sequential_review': True, 'draft_from_rag': True}
                    out["classe"] = instance.get("classe", "unknown")
                    log('final', instance_id, json.dumps(out, indent=2))
                    processed.append(out)
                    success += 1
                except Exception as e:
                    logger.error("Step 3c (REMOVE) parse error %s: %s", instance_id, e)

        except (json.JSONDecodeError, UnicodeDecodeError, AssertionError, jsonschema.exceptions.ValidationError) as e:
            logger.error('Pipeline error for batch %d: %s', batch_id, e)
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
