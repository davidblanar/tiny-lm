import regex as re
from collections import Counter
import json
from src.logger import get_logger
from pathlib import Path
from functools import lru_cache


logger = get_logger(__name__)
N_BYTES = 256


class Tokenizer:
    # Special token strings. The order in self.specials determines their IDs,
    # so changing it invalidates saved tokenizers and encoded data.
    EOT = '<|endoftext|>'
    PROMPT = '<|prompt|>'
    STORY = '<|story|>'
    PAD = '<|pad|>'

    def __init__(self, vocab_size):
        self.vocab_size = vocab_size # Desired vocabulary size
        self.pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
        # Reserve special tokens
        self.specials = [self.EOT, self.PROMPT, self.STORY, self.PAD]
        self.n_specials = len(self.specials)
        special_tok = {}
        for i, item in enumerate(self.specials):
            idx = vocab_size - self.n_specials + i
            special_tok[item] = idx
        self.special_tok = special_tok

        # Build a capturing regex of the special sequences
        special_pat = [re.escape(item) for item in self.specials]
        special_pat = '|'.join(special_pat)
        special_pat = f'({special_pat})'
        special_pat = re.compile(special_pat)
        self.special_pat = special_pat

        self.merges = {}
        self.merges_inv = {}
        self.vocab = {}
        self.logger = logger

    @property
    def eot_id(self):
        return self.special_tok[self.EOT]

    @property
    def prompt_id(self):
        return self.special_tok[self.PROMPT]

    @property
    def story_id(self):
        return self.special_tok[self.STORY]

    @property
    def pad_id(self):
        return self.special_tok[self.PAD]

    def train(self, txt):
        self.logger.info('Training...')
        # Split on special sequences
        pieces = re.split(self.special_pat, txt)
        chunks_enc = []
        self.logger.info('Processing pieces...')
        specials = set(self.specials)
        for piece in pieces:
            if piece in specials:
                # Skip special characters. Training can ignore them
                continue
            # Split using GPT-2 pattern. This avoids creating tokens such as 'dog.', 'dog?', 'dog!'
            txt_chunks = re.findall(self.pat, piece)
            chunks_enc.extend([tuple(c.encode('utf-8')) for c in txt_chunks])
        # Count each chunk. This is done for efficiency. Instead of processing the entire
        # text each time we work on chunks because most of them repeat very often.
        # E.g. "the" will be a common chunk in English text.
        chunks_enc_counts = Counter(chunks_enc)
        chunks_enc_counts = [[list(k), v] for k, v in chunks_enc_counts.items()]

        n_merges = self.vocab_size - N_BYTES - self.n_specials
        merges = {}
        self.logger.info('Merging...')
        for step in range(n_merges):
            if step % 200 == 0:
                self.logger.info(f'Training step {step}')
            counts = {}
            for tokens, freq in chunks_enc_counts:
                self._get_stats(tokens, counts, freq)
            if len(counts) == 0:
                # Nothing else to merge
                break
            top_pair = max(counts, key=counts.get)
            idx = N_BYTES + step
            for i, (tokens, freq) in enumerate(chunks_enc_counts):
                merged = self._merge(tokens, top_pair, idx)
                # Update our chunk table
                chunks_enc_counts[i][0] = merged
            merges[idx] = top_pair
        self.merges = merges
        self.merges_inv = {v:k for k, v in self.merges.items()}
        self._build_vocab()
        return self

    def encode(self, txt):
        pieces = re.split(self.special_pat, txt)
        out = []
        for piece in pieces:
            if piece is None or piece == '':
                # re.split can create empty strings, so skip them
                continue
            if piece in self.special_tok:
                # Append special token ID directly
                out.append(self.special_tok[piece])
            else:
                # Encode text with no special tokens
                out.extend(self._encode_ordinary(piece))
        return out

    def decode(self, ids):
        out = b''
        for i in ids:
            out += self.vocab[i]
        # By default bytes.decode() will error on invalid bytes.
        # Using errors='replace' outputs a special character instead.
        out = out.decode('utf-8', errors='replace')
        return out

    def save(self, path):
        # Merges and special tokens fully define the tokenizer; the vocab is rebuilt from them.
        # Merges are stored as a list in id order because JSON keys can't be tuples or ints,
        # and order matters: later merges are built from earlier ones.
        data = {
            'vocab_size': self.vocab_size,
            'pattern': self.pat.pattern,
            'special_tok': self.special_tok,
            'merges': [[idx, a, b] for idx, (a, b) in sorted(self.merges.items())],
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2))
        self.logger.info(f'Saved tokenizer to {path}')
        return path

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        tok = cls(vocab_size=data['vocab_size'])
        # The pattern and specials are defined in code, so make sure the code still matches what was trained
        if data['pattern'] != tok.pat.pattern:
            raise ValueError('Saved pre-tokenization pattern does not match the current code')
        if data['special_tok'] != tok.special_tok:
            raise ValueError(f'Saved special tokens {data["special_tok"]} do not match current {tok.special_tok}')
        tok.merges = {idx: (a, b) for idx, a, b in data['merges']}
        tok.merges_inv = {v: k for k, v in tok.merges.items()}
        tok._build_vocab()
        tok.logger.info(f'Loaded tokenizer from {path}')
        return tok

    def _get_stats(self, tokens, counts, freq):
        for pair in zip(tokens[:-1], tokens[1:]):
            counts[pair] = counts.get(pair, 0) + freq
        return counts

    def _merge(self, ids, pair, idx):
        res = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                res.append(idx)
                i += 2
            else:
                res.append(ids[i])
                i += 1
        return res

    @lru_cache(maxsize=1024)
    def _chunk_to_ids(self, chunk):
        return chunk.encode('utf-8')

    def _encode_ordinary(self, txt):
        txt_chunks = re.findall(self.pat, txt)
        out = []
        for chunk in txt_chunks:
            tokens = self._chunk_to_ids(chunk)
            while len(tokens) >= 2:  # Guard against a single character being passed - there's nothing to merge
                stats = self._get_stats(tokens, counts={}, freq=1)
                pair = min(stats, key=lambda p: self.merges_inv.get(p, float('inf')))
                if pair not in self.merges_inv:
                    break # Nothing else can be merged
                idx = self.merges_inv[pair]
                tokens = self._merge(tokens, pair, idx)
            out.extend(tokens)
        return out

    def _build_vocab(self):
        vocab = {}
        for i in range(N_BYTES):
            vocab[i] = bytes([i])
        for k, v in self.merges.items():
            vocab[k] = vocab[v[0]] + vocab[v[1]]
        for k, v in self.special_tok.items():
            vocab[v] = k.encode('utf-8')
        self.vocab = vocab
        return self
