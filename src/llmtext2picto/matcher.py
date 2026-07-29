from collections import defaultdict
from dataclasses import dataclass, asdict
import sys
import itertools
import csv
import json
from typing import Dict, List, Tuple

from sentence_transformers import SentenceTransformer
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

def get_device():
    return next(filter(lambda name: getattr(torch, name).is_available(), ['cuda', 'mps', 'cpu']))

class Matcher:
  def __init__(self, data_path: str = None, device: str = None):
    self.device = get_device() if device is None else device
    if data_path is not None:
        self.load(data_path)

  def load(self, data_path):
    loaded = torch.load(data_path, weights_only=False, map_location=self.device)
    for key, value in loaded.items():
      setattr(self, key, value)
    self.model = SentenceTransformer(self.model_name, device=self.device)

  def save(self, data_path):
    torch.save({
      'model_name': self.model_name, 
      'picto2id': self.picto2id, 
      'id2picto': self.id2picto,
      'lemmas': self.lemmas, 
      'definitions': self.definitions,
      'descriptions': self.descriptions,
      'lemma_embeddings': self.lemma_embeddings,
      'definition_embeddings': self.definition_embeddings,
      'description_embeddings': self.description_embeddings,
    }, data_path)

  def train(self, definition_lexicon_path: str, description_lexicon_path: str, model_name="Qwen/Qwen3-Embedding-0.6B", batch_size=64, show_progress_bar=True):
    model = SentenceTransformer(model_name)

    picto2id = defaultdict(lambda: len(picto2id))
    words = []
    num_words = []
    lemmas = []
    definitions = []
    descriptions = []

    with open(definition_lexicon_path) as fp:
      reader = csv.reader(fp, delimiter='\t')
      for picto, lexical_units, definition in reader:
          id = picto2id[picto]
          lexical_units = json.loads(lexical_units)
          for word in lexical_units:
              words.append((id, word))
          lemmas.append(lexical_units[0])
          num_words.append(len(lexical_units))
          definitions.append((id, definition))
              
    with open(description_lexicon_path) as fp:
      reader = csv.reader(fp, delimiter='\t')
      for picto, description in reader:
        id = picto2id[picto]
        descriptions.append((id, description))
   
    def encode(inputs):
      result = torch.zeros((max([x[0] for x in inputs]) + 1, model.get_sentence_embedding_dimension())).float().to(self.device)
      encoded = model.encode(
        [x[1] for x in inputs], batch_size=batch_size, show_progress_bar=show_progress_bar, 
        device=self.device, normalize_embeddings=True, convert_to_tensor=True
      )
      for index, vector in zip([x[0] for x in inputs], encoded):
          result[index] += vector
      return result

    lemma_embeddings = encode(words)
    definition_embeddings = encode(definitions)
    description_embeddings = encode(descriptions)

    for i, length in enumerate(num_words):
      if length > 0:
        lemma_embeddings[i] /= length

    self.model_name = model_name
    self.picto2id = dict(picto2id)
    self.id2picto = {x[1]: x[0] for x in picto2id.items()}
    self.lemmas = lemmas
    self.definitions = [x[1] for x in sorted(definitions)]
    self.descriptions = [x[1] for x in sorted(descriptions)]
    self.lemma_embeddings = lemma_embeddings.to('cpu')
    self.definition_embeddings = definition_embeddings.to('cpu')
    self.description_embeddings = description_embeddings.to('cpu')

  def get_info(self, pictos):
    results = []
    for picto in pictos:
      id = self.picto2id[picto]
      results.append({
        'lemma': self.lemmas[id],
        'definition': self.definitions[id],
        'description': self.descriptions[id],
      })
    return results

  def lookup(self, picto_ids):
    results = []
    for picto_id in picto_ids:
      key = str(picto_id)
      if key not in self.picto2id:
        continue
      idx = self.picto2id[key]
      results.append({
        'picto_id': key,
        'lemma': self.lemmas[idx],
        'definition': self.definitions[idx],
      })
    return results

  def match(self, texts, kbest=5, kind='definition', batch_size=64):
    if len(texts) == 0: return []
    encoded = self.model.encode(texts, batch_size=batch_size, show_progress_bar=False, device=self.device, normalize_embeddings=True, convert_to_tensor=True).float()
    embedding = getattr(self, kind + '_embeddings')  
    scores = self.model.similarity(encoded, embedding.to(self.device)) 
    best = torch.topk(scores, kbest, dim=-1, largest=True) # on récupere la similairté entre les picto et le text

    results = []
    for i, text in enumerate(texts):
      results.append([{
          'picto_id': self.id2picto[index.item()],
          'lemma': self.lemmas[index.item()],
          'definition': self.definitions[index.item()],
          # 'description': self.descriptions[index.item()],
          # 'score': score.item(),
          #'query': text,
          }
          for score, index in zip(best.values[i], best.indices[i])
      ])

    return results

if __name__ == '__main__':
  if len(sys.argv) == 5 and sys.argv[1] == 'train':
    matcher = Matcher()
    matcher.train(sys.argv[2], sys.argv[3])
    matcher.save(sys.argv[4])

  elif len(sys.argv) == 4 and sys.argv[1] == 'match':
    assert sys.argv[3] in ['lemma', 'definition', 'description']
    matcher = Matcher(sys.argv[2])
    result = matcher.match([line.strip() for line in sys.stdin.readlines()], kind=sys.argv[3])
    print(json.dumps(result, indent=2))

  else:
    print(f'USAGE: {sys.argv[0]} train <definitions.csv> <descriptions.csv> <model.pt>', file=sys.stderr)
    print(f'       {sys.argv[0]} match <model.pt> <kind>', file=sys.stderr)
    sys.exit(1)


