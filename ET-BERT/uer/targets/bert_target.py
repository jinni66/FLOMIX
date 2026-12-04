import torch
import torch.nn as nn
from uer.targets import *


class BertTarget(MlmTarget):


    def __init__(self, args, vocab_size):
        super(BertTarget, self).__init__(args, vocab_size)

        self.nsp_linear_1 = nn.Linear(args.hidden_size, args.hidden_size)
        self.nsp_linear_2 = nn.Linear(args.hidden_size, 2)

    def forward(self, memory_bank, tgt):


        assert type(tgt) == tuple
        tgt_mlm, tgt_nsp = tgt[0], tgt[1]
        loss_mlm, correct_mlm, denominator = self.mlm(memory_bank, tgt_mlm)


        output_nsp = torch.tanh(self.nsp_linear_1(memory_bank[:, 0, :]))
        output_nsp = self.nsp_linear_2(output_nsp)
        loss_nsp = self.criterion(self.softmax(output_nsp), tgt_nsp)
        correct_nsp = self.softmax(output_nsp).argmax(dim=-1).eq(tgt_nsp).sum()


        return loss_mlm, loss_nsp, correct_mlm, correct_nsp, denominator
