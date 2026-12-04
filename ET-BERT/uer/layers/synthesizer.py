import torch
import torch.nn as nn
from uer.layers.layer_norm import LayerNorm
from uer.layers.position_ffn import PositionwiseFeedForward


class DenseAttention(nn.Module):


    def __init__(self, seq_length, hidden_size, dropout):
        super(DenseAttention, self).__init__()


        self.F_linear_1 = nn.Linear(hidden_size, seq_length)
        self.relu = nn.ReLU()
        self.F_linear_2 = nn.Linear(seq_length, seq_length)
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)


        self.G_linear = nn.Linear(hidden_size, hidden_size)


        self.final_linear = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden, mask):


        batch_size, seq_length, hidden_size = hidden.size()

        scores = self.relu(self.F_linear_1(hidden))
        scores = self.F_linear_2(scores)
        scores = scores + mask.squeeze(1)
        probs = self.softmax(scores)
        probs = self.dropout(probs)

        values = self.G_linear(hidden)

        output = torch.matmul(probs, values)
        output = self.final_linear(output)

        return output


class RandomAttention(nn.Module):

    def __init__(self, seq_length, hidden_size, dropout):
        super(RandomAttention, self).__init__()

        self.R = nn.Parameter(torch.randn(seq_length, seq_length, dtype=torch.float32))
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)


        self.G_linear = nn.Linear(hidden_size, hidden_size)


        self.final_linear = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden, mask):


        batch_size, seq_length, hidden_size = hidden.size()

        scores = self.R + mask.squeeze(1)
        probs = self.softmax(scores)
        probs = self.dropout(probs)

        values = self.G_linear(hidden)

        output = torch.matmul(probs, values)
        output = self.final_linear(output)

        return output


class ISynthesizer(nn.Module):


    def __init__(self, args):
        super(ISynthesizer, self).__init__()

        self.att = None
        self.dropout_1 = nn.Dropout(args.dropout)
        self.layer_norm_1 = LayerNorm(args.hidden_size)

        self.feed_forward = PositionwiseFeedForward(
            args.hidden_size, args.feedforward_size
        )
        self.dropout_2 = nn.Dropout(args.dropout)
        self.layer_norm_2 = LayerNorm(args.hidden_size)

        if self.__class__.__name__ == 'ISynthesizer':
            raise Exception("ISynthesizer cannot be instantiated.")

    def forward(self, hidden, mask):


        inter = self.dropout_1(self.att(hidden, mask))
        inter = self.layer_norm_1(inter + hidden)
        output = self.dropout_2(self.feed_forward(inter))
        output = self.layer_norm_2(output + inter)
        return output


class DenseSynthesizer(ISynthesizer):


    def __init__(self, args):
        super(DenseSynthesizer, self).__init__(args)


        self.att = DenseAttention(
                args.seq_length, args.hidden_size, args.dropout
            )


class RandomSynthesizer(ISynthesizer):


    def __init__(self, args):
        super(RandomSynthesizer, self).__init__(args)


        self.att = RandomAttention(
                args.seq_length, args.hidden_size, args.dropout
            )


SYNT_TYPE_MAP = {
        'dense': DenseSynthesizer,
        'random': RandomSynthesizer
    }


