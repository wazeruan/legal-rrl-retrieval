"""Hierarchical rhetorical-role tagger: sentence encoder -> sentence context -> emissions -> CRF.

* Sentence vector = mean of the encoder's last hidden state over the attention mask.
* Context over sentences: a 1-layer BiLSTM (``context: bilstm``) or a 2-layer transformer
  with learned positions (``context: transformer``).
* ``load_encoder`` builds either the Hugging Face model named by ``cfg.encoder`` (downloads
  on first use, then uses the local cache) or, with ``cfg.tiny_random_encoder``, a random
  one-layer BERT with a word-level tokenizer built from the training sentences (offline).
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Optional

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
from transformers import AutoConfig, AutoModel, AutoTokenizer, BertConfig, BertModel, PreTrainedTokenizerFast

from rrlir.config import SupervisedTaggerCfg
from rrlir.tagging.supervised.crf import LinearChainCRF

ENCODE_BATCH = 32  # sentences encoded per forward pass
MAX_SENTENCE_POSITIONS = 512  # learned positions in the transformer context; later sentences share the last one
DROPOUT = 0.1
TINY_HIDDEN = 32
SPECIAL_TOKENS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]")
MAX_TINY_VOCAB = 30000
_WORD = re.compile(r"\w+|[^\w\s]+")


def resolve_device(name: str) -> torch.device:
    """``auto`` -> cuda, else mps, else cpu. Any other value is passed to torch unchanged."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


# -- encoder ------------------------------------------------------------------

def build_tiny_tokenizer(sentences: Iterable[str]) -> PreTrainedTokenizerFast:
    """Word-level tokenizer over the sentences' lower-cased words (punctuation is its own token).

    Built offline. Unseen words map to [UNK]. Output is ``[CLS] ... [SEP]``.
    """
    counts = Counter(w for s in sentences for w in _WORD.findall(s.lower()))
    words = [w for w, _ in counts.most_common(MAX_TINY_VOCAB - len(SPECIAL_TOKENS))]
    vocab = {tok: i for i, tok in enumerate([*SPECIAL_TOKENS, *words])}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.Whitespace()  # splits on \w+ and punctuation runs, like _WORD
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]",
    )


def load_encoder(cfg: SupervisedTaggerCfg, *, sentences: Optional[Sequence[str]] = None,
                 tokenizer: Optional[PreTrainedTokenizerFast] = None, pretrained: bool = True):
    """Return ``(tokenizer, encoder)`` for ``cfg``.

    Tiny mode: the tokenizer is ``tokenizer`` if given, else built from ``sentences``; the BERT
    weights are random (seeded by the caller). Pretrained mode: ``AutoTokenizer`` and
    ``AutoModel`` for ``cfg.encoder``. With ``pretrained=False`` only the config is fetched and
    the weights are expected from a checkpoint.
    """
    if cfg.tiny_random_encoder:
        if tokenizer is None:
            if sentences is None:
                raise ValueError("tiny encoder needs training sentences or a tokenizer")
            tokenizer = build_tiny_tokenizer(sentences)
        config = BertConfig(
            vocab_size=len(tokenizer), hidden_size=TINY_HIDDEN, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=2 * TINY_HIDDEN, max_position_embeddings=max(512, cfg.max_sentence_tokens + 2),
        )
        return tokenizer, BertModel(config)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(cfg.encoder)
    if pretrained:
        encoder = AutoModel.from_pretrained(cfg.encoder)
    else:
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(cfg.encoder))
    return tokenizer, encoder


# -- tagger network -----------------------------------------------------------

def _heads(d_model: int) -> int:
    for h in (4, 2):
        if d_model % h == 0:
            return h
    return 1


class RoleTagger(nn.Module):
    def __init__(self, encoder: nn.Module, labels: Sequence[str], cfg: SupervisedTaggerCfg):
        super().__init__()
        self.encoder = encoder
        self.labels = list(labels)
        self.context_kind = cfg.context
        self.freeze_encoder = cfg.freeze_encoder
        self.gradient_checkpointing = False  # trades compute for memory during training; off by default
        enc_dim = encoder.config.hidden_size
        self.dropout = nn.Dropout(DROPOUT)
        if cfg.context == "bilstm":
            self.context = nn.LSTM(enc_dim, cfg.hidden, batch_first=True, bidirectional=True)
            out_dim = 2 * cfg.hidden
        else:
            self.proj = nn.Linear(enc_dim, cfg.hidden)
            self.position = nn.Embedding(MAX_SENTENCE_POSITIONS, cfg.hidden)
            layer = nn.TransformerEncoderLayer(
                d_model=cfg.hidden, nhead=_heads(cfg.hidden), dim_feedforward=2 * cfg.hidden,
                dropout=DROPOUT, batch_first=True,
            )
            self.context = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
            out_dim = cfg.hidden
        self.emission = nn.Linear(out_dim, len(self.labels))
        self.crf = LinearChainCRF(len(self.labels))

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _encode_chunk(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        def run(ids: Tensor, att: Tensor) -> Tensor:
            return self.encoder(input_ids=ids, attention_mask=att).last_hidden_state

        if self.freeze_encoder:
            with torch.no_grad():
                hidden = run(input_ids, attention_mask)
        elif self.gradient_checkpointing and self.training:
            hidden = checkpoint(run, input_ids, attention_mask, use_reentrant=False)
        else:
            hidden = run(input_ids, attention_mask)
        m = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)

    def encode_sentences(self, sentences: Sequence[str], tokenizer: PreTrainedTokenizerFast,
                         max_len: int) -> Tensor:
        """Sentence vectors (T, E) for one document, encoded in mini-batches of ENCODE_BATCH."""
        if len(sentences) == 0:
            raise ValueError("document has no sentences")
        chunks = []
        for start in range(0, len(sentences), ENCODE_BATCH):
            batch = tokenizer(list(sentences[start:start + ENCODE_BATCH]), truncation=True,
                              max_length=max_len, padding=True, return_tensors="pt")
            chunks.append(self._encode_chunk(batch["input_ids"].to(self.device),
                                             batch["attention_mask"].to(self.device)))
        return torch.cat(chunks, dim=0)

    def emissions(self, sent_vecs: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Sentence vectors (B, T, E) -> emission scores (B, T, K)."""
        bsz, steps, _ = sent_vecs.shape
        if mask is None:
            mask = torch.ones(bsz, steps, dtype=torch.bool, device=sent_vecs.device)
        mask = mask.to(torch.bool)
        x = self.dropout(sent_vecs)
        if self.context_kind == "bilstm":
            lengths = mask.sum(dim=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
            out, _ = self.context(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=steps)
        else:
            pos = torch.arange(steps, device=x.device).clamp(max=MAX_SENTENCE_POSITIONS - 1)
            h = self.proj(x) + self.position(pos)[None]
            out = self.context(h, src_key_padding_mask=~mask)
        return self.emission(self.dropout(out))


@torch.no_grad()
def decode_documents(model: RoleTagger, tokenizer: PreTrainedTokenizerFast,
                     documents: Sequence[Sequence[str]], max_len: int) -> list[list[str]]:
    """Viterbi-decoded label names for each document's sentence list, in eval mode."""
    was_training = model.training
    model.eval()
    try:
        out = []
        for sentences in documents:
            if len(sentences) == 0:
                out.append([])
                continue
            vecs = model.encode_sentences(sentences, tokenizer, max_len)
            ids = model.crf.decode(model.emissions(vecs.unsqueeze(0)))[0]
            out.append([model.labels[i] for i in ids])
        return out
    finally:
        model.train(was_training)
