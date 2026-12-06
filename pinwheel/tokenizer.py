"""Byte-level BPE tokenizer (HF `tokenizers`), plus the byte counts that BPB needs."""

from typing import NamedTuple

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

# Reserved from the start so the vocabulary never has to change for chat / SFT later.
SPECIAL_TOKENS = [
    "<|bos|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<|pad|>",
    "<|reserved_0|>",
    "<|reserved_1|>",
    "<|reserved_2|>",
]
BOS = "<|bos|>"


def train_tokenizer(texts, vocab_size: int) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            # One token per digit, so every number is spelled the same way (helps arithmetic).
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def load_tokenizer(path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


class Chat(NamedTuple):
    """How an SFT example is written: head + (prompt text + sep) + tail, then the answer and end."""

    head: list  # token ids before the prompt text
    sep: str  # text encoded together with the prompt text
    tail: list  # token ids after it
    end: int  # ends the answer
    pad: int
    boundary: int  # a prefix-LM prompt runs through the first token of this id (GPTConfig.bidir_until)


def chat_template(tok: Tokenizer) -> Chat:
    """pinwheel's own tokenizer: <|bos|><|user|> prompt <|end|><|assistant|> answer <|end|>.

    Qwen3's (stage 13): plain text, <|endoftext|> prompt\nAnswer: answer\n. The Base models never trained their ChatML
    tokens (<|im_start|> and <|im_end|> have the same embedding as the unused tokens), so the template does without
    them; <|endoftext|> separates documents in their pretraining. The \n is encoded with the prompt text, so the text is
    cut into tokens as in running text ("?\n" is one token), and "Answer" without a space before it marks the end of the
    prompt (a passage or question that has the token would end the prefix-LM prompt early, never let it see the answer).
    """
    if tok.token_to_id("<|im_start|>") is None:
        s = lambda name: tok.token_to_id(f"<|{name}|>")
        return Chat([s("bos"), s("user")], "", [s("end"), s("assistant")], s("end"), s("pad"), s("assistant"))
    tail = tok.encode("Answer:").ids
    eot = tok.token_to_id("<|endoftext|>")
    return Chat([eot], "\n", tail, tok.token_to_id("\u010a"), eot, tail[0])


def bos_id(tok: Tokenizer) -> int:
    """The token every document starts with: <|bos|>, or <|endoftext|> in a tokenizer without one (Qwen3)."""
    bos = tok.token_to_id(BOS)
    return tok.token_to_id("<|endoftext|>") if bos is None else bos


def token_byte_lengths(tok: Tokenizer) -> torch.Tensor:
    """UTF-8 bytes each token stands for; 0 for special tokens, which BPB leaves out.

    Byte-level BPE maps every byte to exactly one character, so the length of a
    token's string is its byte count.
    """
    special = set(SPECIAL_TOKENS)
    lengths = [
        0 if (s := tok.id_to_token(i)) in special else len(s) for i in range(tok.get_vocab_size())
    ]
    return torch.tensor(lengths, dtype=torch.int64)
