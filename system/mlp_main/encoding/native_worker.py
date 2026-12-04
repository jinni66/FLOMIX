import argparse
import ast
import contextlib
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.run_etbert_bulk_io import rewrite
from mlp_main.encoding.encoding import ExactHexTokenizer


class Profile:
    def __init__(self):
        self.times = {}
        self.tokenizer = None
        self.torch = None
        self.device = None
        self.compile_metadata = dict(compile_requested=False, compile_enabled=False)
        self.initialized_at = time.perf_counter()

    def sync(self):
        if self.device is not None and self.device.type == 'cuda':
            self.torch.cuda.synchronize()

    @contextlib.contextmanager
    def stage(self, name):
        self.sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            self.sync()
            self.times[name] = self.times.get(name, 0.) + time.perf_counter() - start

    def install(self, args, torch, device, optimized):
        self.torch, self.device = torch, device
        if optimized:
            args.tokenizer = ExactHexTokenizer(args.tokenizer)
            self.tokenizer = args.tokenizer

    def save(self, prediction_path, optimized):
        payload = dict(self.times, optimized=optimized, forward_batch_size=1,
                       precision='FP32', worker_instrumented_elapsed_s=time.perf_counter()-self.initialized_at,
                       note='Stage times include synchronized GPU work; worker imports and unlisted work are outside named stages. Parent branch span includes child startup and file I/O.')
        payload.update(self.compile_metadata)
        if self.tokenizer is not None:
            payload.update(self.tokenizer.metadata())
        else:
            payload.update(encoding_requested='reference', encoding_enabled=False)
        Path(str(prediction_path)+'.profile.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')


def instrument(source, optimized, compiled=False):
    if compiled and not optimized:
        raise ValueError('Compiled experiment requires exact encoding/bulk I/O baseline')

    checked = rewrite(source)
    tree = checked if optimized else ast.parse(source)
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    body = main.body

    def assigns(node, name):
        return isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)

    def at(name):
        matches = [i for i, node in enumerate(body) if assigns(node, name)]
        if name == 'model':
            matches = [i for i in matches if isinstance(body[i].value, ast.Call) and
                       isinstance(body[i].value.func, ast.Name) and body[i].value.func.id == 'Classifier']
        if name == 'src':
            matches = [i for i in matches if isinstance(body[i].value, ast.Call) and
                       isinstance(body[i].value.func, ast.Attribute) and body[i].value.func.attr == 'LongTensor']
        if len(matches) != 1:
            raise ValueError('Unsupported native assignment: '+name)
        return matches[0]

    expected_context = ast.parse('with torch.no_grad():\n    pass').body[0].items[0]
    contexts = [i for i, node in enumerate(body) if isinstance(node, ast.With) and
                len(node.items) == 1 and ast.dump(node.items[0]) == ast.dump(expected_context)]
    if len(contexts) != 2:
        raise ValueError('Unsupported native no_grad structure')
    warmup, forward = contexts

    sync_dump = ast.dump(ast.parse('if device.type == "cuda":\n    torch.cuda.synchronize()').body[0])
    if any(ast.dump(body[i+1]) != sync_dump for i in [warmup, forward]):
        raise ValueError('Unsupported native CUDA synchronization')
    ranges = {
        at('model'): (at('dataset'), 'model_loading_s'),
        at('dataset'): (at('src'), 'cpu_preprocessing_s'),
        at('src'): (at('num_flows')+1, 'cpu_tensor_construction_s'),
        warmup: (warmup+2, 'warmup_s'),
        forward: (forward+2, 'forward_and_result_transfer_s'),
    }
    if optimized:
        ranges[warmup-4] = (warmup, 'input_transfer_s')
    output = []
    i = 0
    while i < len(body):
        if i not in ranges:
            output.append(body[i]); i += 1; continue
        end, name = ranges[i]
        statements = body[i:end]
        if name == 'cpu_preprocessing_s':
            install = ast.parse('_execution_profile.install(args, torch, device, _execution_optimized)').body
            statements = install + statements
        if name == 'model_loading_s':
            statements = statements + ast.parse('_execution_profile.torch = torch\n_execution_profile.device = device').body
        context = ast.parse('with _execution_profile.stage('+repr(name)+'):\n    pass').body[0]
        context.body = statements
        if compiled and name == 'warmup_s':
            output += ast.parse('model = _compile_model(model, torch, device, _execution_profile)').body
        output.append(context); i = end
    output += ast.parse('_execution_profile.save(args.prediction_path, _execution_optimized)').body
    main.body = output
    return ast.fix_missing_locations(tree)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-file', type=Path, required=True)
    parser.add_argument('--mode', choices=['reference', 'optimized', 'compiled'], required=True)
    options, forward = parser.parse_known_args()
    if forward and forward[0] == '--': forward = forward[1:]
    source = options.source_file.resolve()
    optimized = options.mode != 'reference'
    code = instrument(source.read_text(encoding='utf-8'), optimized, options.mode == 'compiled')
    sys.path.insert(0, str(source.parent))
    sys.argv = [str(source), *forward]
    namespace = dict(__name__='__main__', __file__=str(source), __package__=None,
                     _execution_profile=Profile(), _execution_optimized=optimized)
    if options.mode == 'compiled':
        from mlp_main.compiler.backend import compile_model
        namespace['_compile_model'] = compile_model
    exec(compile(code, str(source), 'exec'), namespace)


if __name__ == '__main__': main()
