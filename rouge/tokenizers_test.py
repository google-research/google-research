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

"""Tests for tokenizers."""

from absl.testing import absltest
from rouge_score import tokenizers


class TokenizersTest(absltest.TestCase):

  def test_default_tokenizer_no_stemmer_init(self):
    tokenizer = tokenizers.DefaultTokenizer(use_stemmer=False)
    self.assertIsInstance(tokenizer, tokenizers.Tokenizer)

    result = tokenizer.tokenize("this is a test")
    self.assertListEqual(["this", "is", "a", "test"], result)

  def test_default_tokenizer_with_stemmer_init(self):
    tokenizer = tokenizers.DefaultTokenizer(use_stemmer=True)
    self.assertIsInstance(tokenizer, tokenizers.Tokenizer)

    result = tokenizer.tokenize("the friends had a meeting")
    self.assertListEqual(["the", "friend", "had", "a", "meet"], result)

  def test_default_tokenizer_drops_non_latin_text(self):
    tokenizer = tokenizers.DefaultTokenizer()
    self.assertListEqual([], tokenizer.tokenize("ربحت الأوروغواي"))
    self.assertListEqual(["2023"], tokenizer.tokenize("عام 2023"))

  def test_unicode_tokenizer_is_a_tokenizer(self):
    self.assertIsInstance(tokenizers.UnicodeTokenizer(), tokenizers.Tokenizer)

  def test_unicode_tokenizer_matches_default_for_ascii(self):
    text = "The quick brown fox, jumps over 2 lazy dogs! it's 3.5"
    self.assertListEqual(
        tokenizers.DefaultTokenizer().tokenize(text),
        tokenizers.UnicodeTokenizer().tokenize(text))

  def test_unicode_tokenizer_arabic(self):
    result = tokenizers.UnicodeTokenizer().tokenize("ربحت الأوروغواي، عام ٢٠٢٣.")
    self.assertListEqual(["ربحت", "الأوروغواي", "عام", "٢٠٢٣"], result)

  def test_unicode_tokenizer_keeps_marks_inside_words(self):
    # Arabic diacritics (Mn) and Devanagari vowel signs (Mc, Mn) must not
    # split a word.
    self.assertListEqual(["مُحَمَّدٌ"],
                         tokenizers.UnicodeTokenizer().tokenize("مُحَمَّدٌ"))
    self.assertListEqual(["हिन्दी", "भाषा"],
                         tokenizers.UnicodeTokenizer().tokenize("हिन्दी, भाषा"))

  def test_unicode_tokenizer_cjk_and_empty(self):
    self.assertListEqual(["今日は天気"],
                         tokenizers.UnicodeTokenizer().tokenize("今日は天気。"))
    self.assertListEqual([], tokenizers.UnicodeTokenizer().tokenize(" ... "))


if __name__ == "__main__":
  absltest.main()
