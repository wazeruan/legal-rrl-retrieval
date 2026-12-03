"""Training, checkpoints and the supervised ``Tagger``.

Checkpoint (``torch.save``) holds the model state, labels, the tagger config, and for the
tiny encoder a tokenizer saved to a sibling directory ``<name>_tokenizer``, so loading never
touches the network. Real-encoder checkpoints need the encoder's config and tokenizer in the
local Hugging Face cache (``cfg.encoder``), which is downloaded on first use (~0.5 GB for
law-ai/InLegalBERT).
"""
from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast

from rrlir.config import Config, SupervisedTaggerCfg
from rrlir.data.base import load_dataset
from rrlir.data.legaleval_rr import load_legaleval_rr
from rrlir.eval.rrl_f1 import rrl_scores
from rrlir.preprocess.sentences import prepare_document
from rrlir.tagging.base import Tagger
from rrlir.tagging.supervised.model import RoleTagger, decode_documents, load_encoder, resolve_device
from rrlir.types import Document
from rrlir.utils.common import set_seed, stable_hash

log = logging.getLogger(__name__)

VALID_FRACTION = 0.2  # deterministic holdout when no dev file is given
WARMUP_FRACTION = 0.1
GRAD_CLIP = 1.0
WEIGHT_DECAY = 0.01


# -- data ---------------------------------------------------------------------

def holdout_split(docs: list[Document], fraction: float = VALID_FRACTION) -> tuple[list[Document], list[Document]]:
    """Deterministic split: documents ordered by a hash of their id, first ``fraction`` become dev."""
    if len(docs) < 2:
        return list(docs), []
    order = sorted(docs, key=lambda d: stable_hash(d.doc_id))
    n_dev = max(1, round(fraction * len(docs)))
    return order[n_dev:], order[:n_dev]


def check_docs(docs: list[Document], labels: list[str]) -> None:
    allowed = set(labels)
    for doc in docs:
        if not doc.sentences or doc.gold_roles is None:
            raise ValueError(f"document {doc.doc_id} needs non-empty sentences and gold roles for supervised training")
        if len(doc.gold_roles) != len(doc.sentences):
            raise ValueError(f"document {doc.doc_id}: {len(doc.gold_roles)} roles for {len(doc.sentences)} sentences")
        bad = sorted(set(doc.gold_roles) - allowed)
        if bad:
            raise ValueError(f"document {doc.doc_id} has labels outside the configured set: {bad}")


def select_training_docs(cfg: Config) -> tuple[list[Document], list[Document]]:
    """Training and dev documents for ``cfg``.

    Pool: ``train_path`` (LegalEval json), or else the dataset's corpus documents that have gold
    roles (sentences are split with the configured splitter). Dev: ``dev_path`` if set, else a
    deterministic 20% holdout of the pool.
    """
    s = cfg.tagger.supervised
    if s.train_path:
        pool = load_legaleval_rr(s.train_path)
    else:
        pool = []
        for doc in load_dataset(cfg.dataset).corpus.values():
            if doc.gold_roles is None:
                continue
            prepare_document(doc, cfg.preprocess.splitter, cfg.preprocess.min_sentence_chars)
            pool.append(doc)
        pool.sort(key=lambda d: d.doc_id)
        if not pool:
            raise ValueError("no corpus documents with gold roles; set tagger.supervised.train_path")
    if s.dev_path:
        return pool, load_legaleval_rr(s.dev_path)
    return holdout_split(pool)


# -- training -----------------------------------------------------------------

def _schedule(opt: torch.optim.Optimizer, total: int, warmup: int) -> LambdaLR:
    """Linear warmup to the base lr, then linear decay to zero."""
    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total - step) / max(1, total - warmup))
    return LambdaLR(opt, factor)


def _tokenizer_dir(checkpoint: Path) -> Path:
    return checkpoint.with_name(checkpoint.stem + "_tokenizer")


def _save(path: Path, model: RoleTagger, tokenizer: PreTrainedTokenizerFast, cfg: SupervisedTaggerCfg,
          labels: list[str], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "labels": list(labels),
        "cfg": cfg.model_dump(mode="json"),
        "tiny": cfg.tiny_random_encoder,
        "tokenizer_dir": None,
        **meta,
    }
    if cfg.tiny_random_encoder:
        tok_dir = _tokenizer_dir(path)
        tokenizer.save_pretrained(tok_dir)
        payload["tokenizer_dir"] = tok_dir.name
    torch.save(payload, path)


def _doc_loss(model: RoleTagger, tokenizer: PreTrainedTokenizerFast, doc: Document,
              label_index: dict[str, int], max_len: int) -> torch.Tensor:
    vecs = model.encode_sentences(doc.sentences, tokenizer, max_len)
    emissions = model.emissions(vecs.unsqueeze(0))
    tags = torch.tensor([[label_index[r] for r in doc.gold_roles]], device=emissions.device)
    return model.crf.neg_log_likelihood(emissions, tags)[0]


def train_tagger(train_docs: list[Document], dev_docs: list[Document], labels: list[str],
                 cfg: SupervisedTaggerCfg, seed: int, *, grad_checkpoint: bool = False) -> Path:
    """Train and write the best-dev checkpoint to ``cfg.checkpoint``. Returns that path.

    Each step accumulates gradients over ``cfg.batch_docs`` documents (one CRF loss per document,
    normalised by its sentence count). Without dev documents the final model is kept.
    """
    if not train_docs:
        raise ValueError("no training documents")
    labels = list(labels)
    check_docs(train_docs, labels)
    check_docs(dev_docs, labels)
    set_seed(seed)
    device = resolve_device(cfg.device)
    tokenizer, encoder = load_encoder(cfg, sentences=[s for d in train_docs for s in d.sentences])
    model = RoleTagger(encoder, labels, cfg).to(device)
    model.gradient_checkpointing = grad_checkpoint
    label_index = {label: i for i, label in enumerate(labels)}

    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    if cfg.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
        groups = [{"params": head_params, "lr": cfg.head_lr}]
    else:
        groups = [{"params": list(model.encoder.parameters()), "lr": cfg.lr},
                  {"params": head_params, "lr": cfg.head_lr}]
    trainable = [p for g in groups for p in g["params"] if p.requires_grad]
    opt = AdamW(groups, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(train_docs) / cfg.batch_docs)
    total = steps_per_epoch * cfg.epochs
    sched = _schedule(opt, total, max(1, int(WARMUP_FRACTION * total)))

    max_len = cfg.max_sentence_tokens
    best_f1 = -math.inf
    best_epoch = 0
    rng = random.Random(seed)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = list(range(len(train_docs)))
        rng.shuffle(order)
        groups_of_docs = [order[i:i + cfg.batch_docs] for i in range(0, len(order), cfg.batch_docs)]
        loss_sum = 0.0
        for group in tqdm(groups_of_docs, desc=f"epoch {epoch}/{cfg.epochs}", leave=False):
            opt.zero_grad(set_to_none=True)
            for idx in group:
                doc = train_docs[idx]
                loss = _doc_loss(model, tokenizer, doc, label_index, max_len)
                per_doc = loss / len(doc.sentences)
                (per_doc / len(group)).backward()
                loss_sum += per_doc.item()
            torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
            opt.step()
            sched.step()
        train_loss = loss_sum / len(train_docs)
        dev_f1: Optional[float] = None
        if dev_docs:
            preds = decode_documents(model, tokenizer, [d.sentences for d in dev_docs], max_len)
            dev_f1 = rrl_scores([d.gold_roles for d in dev_docs], preds, labels)["macro_f1"]
        log.info("epoch %d/%d train loss %.4f dev macro-F1 %s", epoch, cfg.epochs, train_loss,
                 "n/a" if dev_f1 is None else f"{dev_f1:.4f}")
        if dev_docs and dev_f1 > best_f1:
            best_f1, best_epoch = dev_f1, epoch
            _save(Path(cfg.checkpoint), model, tokenizer, cfg, labels,
                  {"best_dev_macro_f1": best_f1, "epoch": epoch, "seed": seed})
            log.info("saved best checkpoint (epoch %d) to %s", epoch, cfg.checkpoint)
    if not dev_docs:
        _save(Path(cfg.checkpoint), model, tokenizer, cfg, labels,
              {"best_dev_macro_f1": None, "epoch": cfg.epochs, "seed": seed})
        log.info("no dev documents: saved final checkpoint to %s", cfg.checkpoint)
    else:
        log.info("best dev macro-F1 %.4f at epoch %d", best_f1, best_epoch)
    return Path(cfg.checkpoint)


def train_from_config(cfg: Config) -> tuple[Path, Optional[float]]:
    """Select documents as ``select_training_docs`` does, train, and return (checkpoint, best dev macro-F1)."""
    train, dev = select_training_docs(cfg)
    log.info("supervised tagger: %d training documents, %d dev documents", len(train), len(dev))
    path = train_tagger(train, dev, cfg.labels, cfg.tagger.supervised, cfg.seed)
    best = torch.load(path, map_location="cpu", weights_only=True).get("best_dev_macro_f1")
    return path, best


# -- loading and inference ----------------------------------------------------

@dataclass
class LoadedTagger:
    model: RoleTagger
    tokenizer: PreTrainedTokenizerFast
    labels: list[str]
    cfg: SupervisedTaggerCfg  # the config the checkpoint was trained with


def load_tagger(path: str | Path, device: Optional[str] = None) -> LoadedTagger:
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    cfg = SupervisedTaggerCfg.model_validate(payload["cfg"])
    tokenizer = None
    if payload["tiny"]:
        tokenizer = PreTrainedTokenizerFast.from_pretrained(path.parent / payload["tokenizer_dir"])
    tokenizer, encoder = load_encoder(cfg, tokenizer=tokenizer, pretrained=False)
    model = RoleTagger(encoder, payload["labels"], cfg)
    model.load_state_dict(payload["model_state"])
    model.to(resolve_device(device or cfg.device)).eval()
    return LoadedTagger(model=model, tokenizer=tokenizer, labels=list(payload["labels"]), cfg=cfg)


class SupervisedTagger(Tagger):
    """Tags documents with a checkpoint trained by ``train_tagger`` (Viterbi over the CRF)."""

    def __init__(self, labels: list[str], cfg: SupervisedTaggerCfg):
        super().__init__(labels)
        path = Path(cfg.checkpoint)
        if not path.exists():
            raise FileNotFoundError(f"tagger checkpoint {path} not found; train it first: "
                                    f"uv run rrlir train-tagger CONFIG")
        self.loaded = load_tagger(path, device=cfg.device)
        if self.loaded.labels != self.labels:
            raise ValueError(f"checkpoint {path} was trained with labels {self.loaded.labels}, "
                             f"but the config has {self.labels}; retrain the tagger")
        self.max_len = self.loaded.cfg.max_sentence_tokens

    def tag(self, doc: Document) -> list[str]:
        if doc.sentences is None:
            raise ValueError(f"document {doc.doc_id} has no sentences; run sentence splitting first")
        labels = decode_documents(self.loaded.model, self.loaded.tokenizer, [doc.sentences], self.max_len)[0]
        if len(labels) != len(doc.sentences):
            raise RuntimeError(f"tagger returned {len(labels)} labels for {len(doc.sentences)} sentences")
        return labels
