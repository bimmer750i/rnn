import torch
from typing import Type
from torch import nn
from dataset import TextDataset


class LanguageModel(nn.Module):
    def __init__(self, dataset: TextDataset, embed_size: int = 256, hidden_size: int = 256,
                 rnn_type: Type = nn.RNN, rnn_layers: int = 1):
        """
        Model for text generation
        :param dataset: text data dataset (to extract vocab_size and max_length)
        :param embed_size: dimensionality of embeddings
        :param hidden_size: dimensionality of hidden state
        :param rnn_type: type of RNN layer (nn.RNN or nn.LSTM)
        :param rnn_layers: number of layers in RNN
        """
        super().__init__()
        self.dataset = dataset  # required for decoding during inference
        self.vocab_size = dataset.vocab_size
        self.max_length = dataset.max_length
        self.embedding = nn.Embedding(self.vocab_size, embed_size)
        self.rnn = rnn_type(embed_size, hidden_size, num_layers=rnn_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, self.vocab_size)

    def forward(self, indices: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Compute forward pass through the model and
        return logits for the next token probabilities
        :param indices: LongTensor of encoded tokens of size (batch_size, length)
        :param lengths: LongTensor of lengths of size (batch_size, )
        :return: FloatTensor of logits of shape (batch_size, length, vocab_size)
        """
        # This is a placeholder, you may remove it.
        logits = torch.randn(
            indices.shape[0], indices.shape[1], self.vocab_size,
            device=indices.device
        )
        max_len = lengths.max().item()
        indices = indices[:, :max_len]

        embeds = self.embedding(indices.clamp(min=0))
        packed_seq = nn.utils.rnn.pack_padded_sequence(embeds, lengths.cpu(), batch_first=True, enforce_sorted=False)
        output, _ = self.rnn(packed_seq)
        output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True)
        logits = self.linear(output)
        return logits

    @torch.inference_mode()
    def inference(self, prefix: str = '', temp: float = 1.) -> str:
        """
        Generate new text with an optional prefix
        :param prefix: prefix to start generation
        :param temp: sampling temperature
        :return: generated text
        """
        self.eval()
        # This is a placeholder, you may remove it.
        device = next(self.parameters()).device

        tokens = [self.dataset.bos_id]
        if prefix:
            tokens += self.dataset.text2ids(prefix)

        hidden = None
        for token_id in tokens[:-1]:
            inp = torch.tensor([[token_id]], device=device)
            emb = self.embedding(inp)
            output, hidden = self.rnn(emb, hidden)

        current_token = torch.tensor([[tokens[-1]]], device=device)
        generated_ids = list(tokens)

        for _ in range(self.max_length - len(generated_ids)):
            emb = self.embedding(current_token)
            output, hidden = self.rnn(emb, hidden)
            logits = self.linear(output.squeeze(1)) / temp
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            token_id = next_token.item()
            generated_ids.append(token_id)
            if token_id == self.dataset.eos_id:
                break
            current_token = next_token.unsqueeze(0) if next_token.dim() == 1 else next_token

        result_ids = generated_ids[1:]
        if result_ids and result_ids[-1] == self.dataset.eos_id:
            result_ids = result_ids[:-1]

        generated = self.dataset.ids2text(result_ids)
        return generated
