from uer.decoders import *
from uer.layers import *
from uer.targets import *


class T5Target(LmTarget):


    def __init__(self, args, vocab_size):
        super(T5Target, self).__init__(args, vocab_size)

        self.embedding = str2embedding[args.tgt_embedding](args, vocab_size)

        self.decoder = str2decoder[args.decoder](args)

    def forward(self, memory_bank, tgt):


        tgt_in, tgt_out, src = tgt

        emb = self.embedding(tgt_in, None)

        hidden = self.decoder(memory_bank, emb, (src,))


        loss, correct, denominator = self.lm(hidden, tgt_out)

        return loss, correct, denominator
