import torch
import torch.nn.functional as F


class Generator:
    def __init__(self, config, model, tokenizer):
        self.config = config
        self.model = model
        self.tokenizer = tokenizer

    def generate(self, input_, max_len=None, device=None, top_k=None, temperature=1.0):
        assert temperature >= 0, "Temperature must be >= 0"
        tokens = self.tokenizer.encode(input_)
        tokens = torch.tensor(tokens).view(1, len(tokens))
        if device is not None:
            tokens = tokens.to(device)
        with torch.no_grad():
            while True:
                # We only keep the last context_len tokens, re-cropped every step
                # so the model sees the tokens it has generated so far.
                cropped = tokens[:, -self.config.context_len:]
                logits = self.model(cropped)
                # We only want to focus on the last prediction in the sequence.
                # This gives us the probabilities of what comes next after the current
                # sequence end.
                logits = logits[-1, :]
                # Apply temperature
                if temperature == 0:
                    top_k = 1
                else:
                    logits = logits / temperature
                if top_k is not None:
                    top_values, top_indices = torch.topk(logits, k=top_k, dim=-1)
                    probs = F.softmax(top_values, dim=-1)
                    idx = torch.multinomial(probs, num_samples=1)
                    idx = top_indices[idx].view(1, 1)
                else:
                    probs = F.softmax(logits, dim=-1)
                    idx = torch.multinomial(probs, num_samples=1).view(1, 1)
                tokens = torch.cat([tokens, idx], dim=-1)
                if idx.item() == self.tokenizer.eot_id or (max_len is not None and tokens.shape[1] >= max_len):
                    # We've hit the <|endoftext|> token or the length limit
                    break
        tokens = tokens.view(tokens.shape[1]).tolist()
        out = self.tokenizer.decode(tokens)
        return out
