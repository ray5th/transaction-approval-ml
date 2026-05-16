"""Text normalization and transaction text construction for NLP encoding."""
from __future__ import annotations

import re
import unicodedata
from typing import List


class TextPreprocessor:
    """Normalizes raw transaction text before sentence-transformer encoding."""

    _WHITESPACE = re.compile(r"\s+")
    _NON_ALNUM = re.compile(r"[^a-z0-9\s\-]")

    def clean(self, text: str) -> str:
        """Lowercase, unicode-normalize, strip non-alphanumeric, collapse whitespace."""
        text = unicodedata.normalize("NFKD", text)
        text = text.encode("ascii", "ignore").decode("ascii")
        text = text.lower()
        text = self._NON_ALNUM.sub(" ", text)
        text = self._WHITESPACE.sub(" ", text).strip()
        return text

    def build_transaction_text(self, merchant_name: str, description: str) -> str:
        """Concatenate merchant name and description with [SEP] token.

        The [SEP] delimiter aligns with MiniLM's sentence-pair pre-training,
        producing better-separated semantic representations than plain concat.
        """
        return f"{self.clean(merchant_name)} [SEP] {self.clean(description)}"

    def clean_batch(self, texts: List[str]) -> List[str]:
        return [self.clean(t) for t in texts]

    def build_batch(
        self,
        merchant_names: List[str],
        descriptions: List[str],
    ) -> List[str]:
        return [
            self.build_transaction_text(m, d)
            for m, d in zip(merchant_names, descriptions)
        ]
