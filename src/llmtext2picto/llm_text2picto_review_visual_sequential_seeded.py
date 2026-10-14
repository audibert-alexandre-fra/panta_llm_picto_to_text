import os
from pathlib import Path
import csv
import json
import sys
import traceback
import logging
import re
import time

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
    logger = logging.getLogger('llm_text2picto_review_visual_sequential_seeded')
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

    # LLM-generated first sequence (replaces the externally provided 'picto' seed;
    # the seed's picto_ids stay in the candidate pool, unmarked).
    "compose_picto": f'''You are translating a sentence into a pictogram sequence for Augmentative and
Alternative Communication (AAC). The reader only sees the pictograms, in order, so the sequence
must let them recover the meaning of the sentence on its own.

Each candidate below comes from a pictogram lexicon and carries a `lemma` (a short, often
ambiguous label), usually a `definition` (what the pictogram means) and a `description` (what
the pictogram actually shows — this is what the reader sees).

GENERAL RULES
1. The source text is always correct as written. Never reinterpret, correct, or paraphrase it.
2. A pictogram sequence is not a word-for-word rendering: it carries the message with as few
   pictograms as the meaning allows, but never drops a concept the message needs. Dropping a
   needed concept is a worse error than keeping one pictogram too many.

HOW TO BUILD THE SEQUENCE
1. Split the sentence into its message units, in the order of the sentence: participants
   (subject, object, key persons and things), the main predicate (action, state or sensation),
   and the markers that change the meaning (negation, tense, question, location, direction,
   agent, instrument, possession).
2. For every unit, choose exactly one candidate:
   - SEMANTIC FIT first: the `definition` must match the sense the sentence uses; the same
     lemma can name unrelated senses.
   - DEPICTION second: among fitting candidates, prefer the `description` the reader would
     recognise fastest and that could only mean this.
   - CONTEXT third: the depiction should fit the situation of the sentence.
3. If no candidate names a unit exactly, take the closest candidate in the same domain (a
   hypernym, a related symptom, the specialist or equipment involved) rather than leaving a gap.
   Never pick a candidate that only shares a word root or substring with the unit.
4. Leave out what carries no meaning on its own: articles, partitives, auxiliaries, copulas,
   light verbs whose meaning is entirely in their complement (avoir faim, faire attention, il
   fait beau), and purely grammatical prepositions (possessive 'de', 'à' before an indirect
   object). Keep possessives, negation, causative verbs, the agent of a passive ('par'), and
   prepositions that carry a relation ('avec', 'sans', 'dans', 'sur', 'sous', 'pour', 'contre').
   A verb that is the only predicate of its clause is kept (aller bien, être fatigué when no
   'tired' state exists).
5. Represent tense as a time marker ('past', 'future') right before the verb in base form; add
   nothing for the present tense.
6. If the sentence is a question, end the sequence with the 'question' marker, even when it
   contains an interrogative word.
7. Courtesy formulas ('s'il vous plaît', 'merci') are message units: keep them when a
   candidate exists.
8. Keep the order of the sentence. Never output two pictograms for the same unit. Use only
   picto_ids from the candidate list.

9. Never render a French auxiliary (avoir/être in a compound tense), a copula before an
   adjective or state, an article, 'of'/'de', the euphonic '-t-', 'est-ce que', or a pronoun that
   only repeats a subject already present in an inverted question.

FINAL CHECK — before answering, read the sequence as the reader would and verify:
- Negation: if the text is negative (ne ... pas / plus / jamais / rien / personne, sans, ni),
  the sequence shows it exactly once — either a negation pictogram or a lemma that is itself
  negative ('dislike', 'nothing'). Never both.
- "ne ... plus" is a negation exactly like "ne ... pas": it is rendered by ONE negation
  pictogram ('no') and nothing else. The 'plus' of "ne ... plus" is never a 'more', 'plus' or
  '+' pictogram: that pictogram means addition or comparison ("plus de sucre", "le plus grand")
  and only renders 'plus' when there is no 'ne'.
- Every participant and the object of every verb in the text is present.
- Nothing in the sequence is absent from the text.

EXAMPLES (candidate lists abridged)

Text: "est-ce que ton chat a mangé les croquettes ?"
Sequence: [{{"lemma": "your", "picto_id": "300"}}, {{"lemma": "cat", "picto_id": "301"}}, {{"lemma": "past", "picto_id": "302"}}, {{"lemma": "eat", "picto_id": "303"}}, {{"lemma": "pet food", "picto_id": "304"}}, {{"lemma": "question", "picto_id": "305"}}]
(the possessive is kept; "est-ce que" and "les" carry nothing; "a" is absorbed by "past")

Text: "la lettre a été envoyée par ma sœur"
Sequence: [{{"lemma": "letter", "picto_id": "310"}}, {{"lemma": "past", "picto_id": "311"}}, {{"lemma": "send", "picto_id": "312"}}, {{"lemma": "by", "picto_id": "313"}}, {{"lemma": "my", "picto_id": "314"}}, {{"lemma": "sister", "picto_id": "315"}}]
("par" introduces the agent: without it the reader cannot tell who sent what)

Text: "je n'ai plus de mangues" (no candidate for "mango", but a "fruit" candidate exists)
Sequence: [{{"lemma": "I", "picto_id": "320"}}, {{"lemma": "no more", "picto_id": "321"}}, {{"lemma": "fruit", "picto_id": "322"}}]
(the closest available concept replaces the missing one instead of leaving the object out)

Output a single JSON list with the schema:
{json.dumps(schemas["lemma+picto"])}

Original text (in {source_language}):
{{text}}

Candidates:
{{candidates}}
''',

    # REPLACE + ADD + REMOVE merged into a single call.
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


DRAFT_MODES = ('seed', 'llm')
REVIEW_MODES = ('sequential', 'merged', 'remove', 'none')


class Pipeline:
    """Seeded text -> pictogram pipeline.

    concepts (LLM) -> RAG -> first sequence -> review -> final sequence

    draft='seed': the first sequence is the instance's 'picto' field, as is.
    draft='llm' : the first sequence is generated by the LLM (COMPOSE) from the
                  RAG candidates; the 'picto' field's ids are still injected
                  into the candidate pool, unmarked.
    review='sequential': REPLACE -> ADD -> REMOVE (3 LLM calls, original behaviour)
    review='merged'    : one REVIEW call doing the three passes
    review='remove'    : REMOVE only
    review='none'      : the first sequence is the final one
    """

    def __init__(self, llm, matcher, descriptions, logger, draft='seed', review='merged',
                 rag_kbest=5, rag_max=100, reasoning='low', max_new_tokens=8192,
                 text_column='text', constrain_ids=False):
        assert draft in DRAFT_MODES, draft
        assert review in REVIEW_MODES, review
        self.llm, self.matcher, self.descriptions, self.logger = llm, matcher, descriptions, logger
        self.draft, self.review = draft, review
        self.rag_kbest, self.rag_max = rag_kbest, rag_max
        self.reasoning, self.max_new_tokens = reasoning, max_new_tokens
        self.text_column = text_column
        # constrain_ids: picto_id is decoded from an enum of the instance's allowed ids,
        # so the model cannot output an id outside the candidate pool.
        self.constrain_ids = constrain_ids
        self.timings = {}

    def _generate(self, step, messages, schema):
        start = time.perf_counter()
        outputs = self.llm.inference_batch(messages, schema, max_new_tokens=self.max_new_tokens,
                                           reasoning=self.reasoning, temperature=0.0)
        self.timings[step] = self.timings.get(step, 0.0) + time.perf_counter() - start
        return outputs

    def _prompt(self, name, text, **fields):
        content = prompts[name].replace("{text}", text)
        for key, value in fields.items():
            content = content.replace("{" + key + "}", json.dumps(value, ensure_ascii=False))
        return [{"role": "user", "content": content}]

    def concepts_and_candidates(self, states):
        """Step 1 + 2: concept generation then RAG; seed ids injected into the pool."""
        outputs = self._generate('concepts', [
            [{"role": "user", "content": prompts["concepts_for_rag"] + s['text']}] for s in states
        ], schemas["lemma+definition"])
        kept, all_definitions = [], []
        for s, (_, response) in zip(states, outputs):
            try:
                parsed = parse_json(response.strip())
                assert len(parsed) > 0
                validate(instance=parsed, schema=schemas["lemma+definition"])
                all_definitions.append([x['lemma'] + ': ' + x['definition'] for x in parsed])
                kept.append(s)
            except Exception as e:
                self.logger.error("Step 1 (concepts) parse error %s: %s", s['id'], e)
        if not kept:
            return []

        start = time.perf_counter()
        flat_definitions = [d for defs in all_definitions for d in defs]
        flat_found = self.matcher.match(flat_definitions, kbest=self.rag_kbest)
        offset = 0
        for s, defs in zip(kept, all_definitions):
            found = flat_found[offset:offset + len(defs)]
            offset += len(defs)
            seen, candidates = set(), []
            for depth in range(self.rag_kbest):
                for item in found:
                    if item[depth]['picto_id'] not in seen:
                        candidates.append(item[depth])
                        seen.add(item[depth]['picto_id'])
                    if len(candidates) >= self.rag_max: break
                if len(candidates) >= self.rag_max: break
            # The seed ids are always part of the pool (seed and llm draft modes alike).
            resolved = self.matcher.lookup(s['instance'].get('picto', []))
            injected = [p for p in resolved if p['picto_id'] not in seen]
            candidates = (injected + candidates)[:max(self.rag_max, len(injected))]
            s['seed'] = strip_descriptions(resolved)
            s['candidates'] = enrich_with_descriptions(candidates, self.descriptions)
            s['cand_dict'] = {c['picto_id']: c for c in s['candidates']}
        self.timings['rag'] = self.timings.get('rag', 0.0) + time.perf_counter() - start
        return kept

    def _allowed_ids(self, s, subset_of_input):
        return [p['picto_id'] for p in s['sequence']] if subset_of_input else list(s['cand_dict'])

    def _parse_ids(self, step, s, response, subset_of_input):
        """Return the allowed picto_ids of one response; raise on unusable output."""
        parsed = parse_json(response)
        assert len(parsed) > 0
        validate(instance=parsed, schema=schemas["lemma+picto"])
        ids = [p['picto_id'] for p in parsed]
        allowed = {p['picto_id'] for p in s['sequence']} if subset_of_input else s['cand_dict']
        # An id outside the pool is dropped rather than losing the whole instance
        # (it is almost always a single hallucination).
        rejected = [i for i in ids if i not in allowed]
        if rejected:
            self.logger.warning("Step %s %s: dropped ids not in pool %s", step, s['id'], rejected)
            ids = [i for i in ids if i in allowed]
        assert ids, f"{step}: no allowed picto"
        return collapse_consecutive_duplicates(ids, s['cand_dict'])

    def _apply(self, step, states, prompt_name, fields_fn, subset_of_input=False):
        """Run one LLM correction step; on failure the previous sequence is kept."""
        if not states:
            return []
        schema = schemas["lemma+picto"]
        if self.constrain_ids:
            schema = []
            for s in states:
                one = json.loads(json.dumps(schemas["lemma+picto"]))
                one['items']['properties']['picto_id'] = {"type": "string",
                                                          "enum": sorted(set(self._allowed_ids(s, subset_of_input)))}
                schema.append(one)
        messages = [self._prompt(prompt_name, s['text'], **fields_fn(s)) for s in states]
        start = time.perf_counter()
        outputs = self.llm.inference_batch(
            messages, schema, max_new_tokens=self.max_new_tokens, reasoning=self.reasoning,
            temperature=0.0)
        self.timings[step] = self.timings.get(step, 0.0) + time.perf_counter() - start
        kept = []
        for s, (_, response) in zip(states, outputs):
            try:
                ids = self._parse_ids(step, s, response, subset_of_input)
            except Exception as e:
                self.logger.error("Step %s parse error %s: %s", step, s['id'], e)
                ids = None
            if ids is not None:
                s['sequence'] = [{'lemma': s['cand_dict'][i]['lemma'], 'picto_id': i} for i in ids]
                s['trace'][step] = lemma_string(s['sequence'])
                kept.append(s)
            else:
                # Fall back to the current sequence (or the seed for compose) instead of dropping.
                previous = s.get('sequence') or s.get('seed')
                if previous:
                    s['sequence'] = previous
                    s['trace'][step] = 'FALLBACK'
                    kept.append(s)
        return kept

    def run(self, instances, ids):
        states = [{'instance': inst, 'id': iid, 'text': inst[self.text_column], 'trace': {}}
                  for inst, iid in zip(instances, ids)]
        states = self.concepts_and_candidates(states)

        if self.draft == 'seed':
            seeded = []
            for s in states:
                if not s['seed']:
                    self.logger.error("Instance %s: no proposed picto_id resolved, skipping", s['id'])
                    continue
                for p in s['seed']:
                    s['cand_dict'].setdefault(p['picto_id'], p)
                s['sequence'] = s['seed']
                s['trace']['draft'] = lemma_string(s['sequence'])
                seeded.append(s)
            states = seeded
        else:
            states = self._apply('compose', states, 'compose_picto',
                                 lambda s: {'candidates': s['candidates']})

        described = lambda s: enrich_with_descriptions(s['sequence'], self.descriptions)
        if self.review == 'sequential':
            states = self._apply('replace', states, 'replace_picto',
                                 lambda s: {'proposed': described(s), 'candidates': s['candidates']})
            states = self._apply('add', states, 'add_picto',
                                 lambda s: {'sequence': s['sequence'], 'candidates': s['candidates']})
            states = self._apply('remove', states, 'remove_picto',
                                 lambda s: {'sequence': s['sequence']}, subset_of_input=True)
        elif self.review == 'merged':
            states = self._apply('review', states, 'review_picto',
                                 lambda s: {'sequence': described(s), 'candidates': s['candidates']})
        elif self.review == 'remove':
            states = self._apply('remove', states, 'remove_picto',
                                 lambda s: {'sequence': s['sequence']}, subset_of_input=True)

        results = []
        for s in states:
            fixed = fix_ne_plus(s['text'], s['sequence'], self.matcher)
            if fixed != s['sequence']:
                s['sequence'] = fixed
                s['trace']['ne_plus'] = lemma_string(fixed)
            out = dict(s['instance'])
            out['pictos'] = [p['picto_id'] for p in s['sequence']]
            out['tokens'] = lemma_string(s['sequence'])
            out['id'] = s['id']
            out['trace'] = json.dumps(s['trace'], ensure_ascii=False)
            out['flags'] = {'do_rag': True, 'visual_review': True, 'draft': self.draft, 'review': self.review,
                            'seeded_from_picto': True}
            out['classe'] = s['instance'].get('classe', 'unknown')
            results.append(out)
        return results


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
        draft: str = 'seed',
        review: str = 'merged',
        rag_kbest: int = 5,
        rag_max: int = 100,
        batch_size: int = BATCH_SIZE,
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
    logger = setup_logger(log_file, 'DEBUG' if debug else log_level)
    logger.info("Starting llm_text2picto_review_visual_sequential_seeded draft=%s review=%s", draft, review)
    logger.info("output_path=%s model=%s dataset_path=%s", output_path, model, dataset_path)

    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        path = Path(__file__).resolve().parent
        model = str(path / "models" / model)
        logger.info("Running in offline mode. Loading model from %s", model)

    if num_shards > 1:
        base, ext = os.path.splitext(output_path)
        output_path = f"{base}_{shard}{ext}"

    assert num_shards >= 1
    assert shard >= 0 and shard < num_shards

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
    # 'cuda' is ~10x faster for RAG and fits next to the LLM when
    # gpu_memory_utilization leaves ~2 GB free (embedding model is 0.6B).
    matcher = Matcher(matcher_model, device=matcher_device)
    logger.info("Matcher loaded from %s", matcher_model)

    if dataset_path.endswith('.parquet'):
        instances = list(Dataset.from_parquet(dataset_path))
    elif dataset_path.endswith('.json'):
        instances = read_json(dataset_path)[shard::num_shards]
    else:
        instances = list(load_dataset(dataset_path, split=dataset_split).shard(num_shards, shard))
    logger.info("Dataset loaded: %d instances", len(instances))

    # Both draft modes need the 'picto' field: as the first sequence (seed) or
    # as ids injected into the candidate pool (llm).
    instances = [inst for inst in instances if inst.get('picto')]
    if not instances:
        logger.warning("No instances with picto field, nothing to do")
        return

    pipeline = Pipeline(llm, matcher, descriptions, logger, draft=draft, review=review,
                        rag_kbest=rag_kbest, rag_max=rag_max, reasoning=reasoning, text_column=text_column)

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
        todo = [(i, b) for i, b in zip(ids, batch) if i not in done]
        if not todo:
            continue
        ids, batch = map(list, zip(*todo))
        for out in pipeline.run(batch, ids):
            if result_column != 'pictos':
                out[result_column] = out.pop('pictos')
            logger.debug("%s -> %s", out[text_column], out['tokens'])
            processed.append(out)
        num += 1
        if num % save_every == 0:
            save(processed)
            logger.info("Saved checkpoint at %d instances", len(processed))
    logger.info("Done: %d/%d successful; step timings (s): %s", len(processed), len(instances),
                json.dumps({k: round(v, 1) for k, v in pipeline.timings.items()}))
    save(processed)
    llm.cleanup()


if __name__ == '__main__':
    from fire import Fire
    Fire(main)
