# coding=utf-8
# Copyright 2026 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Library containing Tokenizer definitions.

The RougeScorer class can be instantiated with the tokenizers defined here. New
tokenizers can be defined by creating a subclass of the Tokenizer abstract class
and overriding the tokenize() method.
"""
import abc
import unicodedata

from nltk.stem import porter
from rouge_score import tokenize


class Tokenizer(abc.ABC):
  """Abstract base class for a tokenizer.

  Subclasses of Tokenizer must implement the tokenize() method.
  """

  @abc.abstractmethod
  def tokenize(self, text):
    raise NotImplementedError("Tokenizer must override tokenize() method")


class DefaultTokenizer(Tokenizer):
  """Default tokenizer which tokenizes on whitespace."""

  def __init__(self, use_stemmer=False):
    """Constructor for DefaultTokenizer.

    Args:
      use_stemmer: boolean, indicating whether Porter stemmer should be used to
      strip word suffixes to improve matching.
    """
    self._stemmer = porter.PorterStemmer() if use_stemmer else None

  def tokenize(self, text):
    return tokenize.tokenize(text, self._stemmer)


class UnicodeTokenizer(Tokenizer):
  """Tokenizer that keeps words in any script (Arabic, Hebrew, Hindi, CJK, ...).

  The DefaultTokenizer replaces every character outside a-z and 0-9 with a
  space, as the original ROUGE script does. Text in other scripts therefore
  becomes empty and every score is 0, even for identical texts. This tokenizer
  lowercases the text and splits it on anything that is not a letter, a digit
  or a combining mark. Marks (for example Arabic diacritics or Devanagari
  vowel signs) stay attached to their word. It does not stem or otherwise
  normalize the text.

  Scores for text that only uses a-z and 0-9 are the same as with the
  DefaultTokenizer without a stemmer.
  """

  def tokenize(self, text):
    tokens = []
    current = []
    for char in text.lower():
      if char.isalnum() or unicodedata.category(char).startswith("M"):
        current.append(char)
      elif current:
        tokens.append("".join(current))
        current = []
    if current:
      tokens.append("".join(current))
    return tokens
