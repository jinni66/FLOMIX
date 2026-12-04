import ast
import hashlib
import inspect
import json
import re
from pathlib import Path

AUDITED_SHA256 = '666bb17d5fba779008cdaa7bb0ed819c9ce57b1a539236267532632916721c90'
HEX = re.compile(r'[0-9a-f]{2}(?:[ \t\r\n]+[0-9a-f]{2})*\Z')


def canonical_ast(node):


    if isinstance(node, ast.AST):
        name = type(node).__name__
        if name == 'Index':
            return canonical_ast(node.value)
        if name == 'ExtSlice':
            return ['Tuple', [['elts', canonical_ast(node.dims)], ['ctx', ['Load', []]]]]
        fields = []
        for key, value in ast.iter_fields(node):
            if key == 'type_params' and value == []:
                continue
            fields.append([key, canonical_ast(value)])
        return [name, fields]
    if isinstance(node, list):
        return [canonical_ast(item) for item in node]
    if isinstance(node, bytes):
        return ['bytes', node.hex()]
    if isinstance(node, complex):
        return ['complex', node.real, node.imag]
    if node is Ellipsis:
        return ['ellipsis']
    return node


def source_digest(source):
    encoded = json.dumps(canonical_ast(ast.parse(source)), ensure_ascii=True, separators=(',', ':'))
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


class ExactHexTokenizer:
    def __init__(self, tokenizer):
        self.native = tokenizer
        self.table = None
        self.fast_rows = 0
        self.fallback_rows = 0
        self.reason = None
        try:
            module = inspect.getmodule(type(tokenizer))
            if module.__name__ != 'uer.utils.tokenizers':
                raise ValueError('not native UER tokenizer module')
            actual = source_digest(Path(module.__file__).read_text(encoding='utf-8'))
            if actual != AUDITED_SHA256:
                raise ValueError('unaudited tokenizer source; original path retained; file='+str(module.__file__)+
                                 '; canonical_actual='+actual+'; canonical_expected='+AUDITED_SHA256)
            if type(tokenizer) is not module.BertTokenizer or tokenizer.sp_model:
                raise ValueError('requires original non-SentencePiece BertTokenizer')
            if (type(tokenizer.basic_tokenizer) is not module.BasicTokenizer or
                    type(tokenizer.wordpiece_tokenizer) is not module.WordpieceTokenizer or
                    tokenizer.tokenize.__func__ is not module.BertTokenizer.tokenize or
                    'tokenize' in vars(tokenizer.basic_tokenizer) or
                    'tokenize' in vars(tokenizer.wordpiece_tokenizer)):
                raise ValueError('custom tokenizer methods are unsupported')
            self.table = {format(i, '02x'): tuple(tokenizer.tokenize(format(i, '02x'))) for i in range(256)}
        except (AttributeError, OSError, TypeError, ValueError) as exc:
            self.reason = str(exc)

    def __getattr__(self, key):
        return getattr(self.native, key)

    def tokenize(self, text):
        stripped = text.strip(' \t\r\n') if isinstance(text, str) else None
        if self.table is not None and stripped is not None and (not stripped or HEX.fullmatch(stripped)):
            self.fast_rows += 1
            return [piece for word in stripped.split() for piece in self.table[word]]
        self.fallback_rows += 1
        return self.native.tokenize(text)

    def metadata(self):
        return dict(encoding_requested='exact_hex', encoding_enabled=self.table is not None,
                    encoding_fallback_reason=self.reason, fast_rows=self.fast_rows,
                    fallback_rows=self.fallback_rows, table_entries=len(self.table or {}),
                    scope='fixed tokenizer/vocabulary only; no per-flow feature or prediction cache')
