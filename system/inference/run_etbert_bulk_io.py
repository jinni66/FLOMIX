import argparse
import ast
import sys
from pathlib import Path


def rewrite(source):
    tree=ast.parse(source)
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    expected_context=ast.parse('with torch.no_grad():\n    pass').body[0].items[0]
    contexts=[n for n in main.body if isinstance(n,ast.With) and len(n.items)==1
        and ast.dump(n.items[0])==ast.dump(expected_context)]
    if len(contexts)!=2: raise ValueError('Unsupported ET-BERT warmup/inference structure')
    warmup,inference=contexts
    if any(ast.dump(n.items[0])!=ast.dump(expected_context) for n in contexts):
        raise ValueError('Expected original FP32 torch.no_grad contexts')
    if len(inference.body)!=2 or not isinstance(inference.body[1],ast.For):
        raise ValueError('Unsupported ET-BERT inference loop')
    loop=inference.body[1]
    expected=ast.parse('''for src_batch, seg_batch in batch_loader(args.batch_size, src, seg):
    src_batch = src_batch.to(device)
    seg_batch = seg_batch.to(device)
    _, logits = model(src_batch, None, seg_batch)
    pred = torch.argmax(logits, dim=1)
    pred_ids = pred.cpu().numpy().tolist()
    preds_all.extend(pred_ids)
    for offset, pred_id in enumerate(pred_ids):
        results.append([flow_ids[index + offset], id2label[pred_id], label_names[index + offset], pred_id, labels[index + offset]])
    index += len(pred_ids)
''').body[0]
    if ast.dump(loop)!=ast.dump(expected):
        raise ValueError('Unsupported ET-BERT loop; original source changed. Use original I/O mode.')
    transfer=ast.parse('''if args.batch_size != 1:
    raise ValueError('Bulk I/O optimization requires expert forward batch=1')
if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
    raise ValueError('Bulk I/O optimization requires original FP32 model')
src = src.to(device)
seg = seg.to(device)
''').body
    pos=main.body.index(warmup)
    main.body[pos:pos]=transfer
    replacement=ast.parse('''device_predictions = []
for src_batch, seg_batch in batch_loader(args.batch_size, src, seg):
    _, logits = model(src_batch, None, seg_batch)
    device_predictions.append(torch.argmax(logits, dim=1))
preds_all = torch.cat(device_predictions, dim=0).cpu().numpy().tolist()
for index, pred_id in enumerate(preds_all):
    results.append([flow_ids[index], id2label[pred_id], label_names[index], pred_id, labels[index]])
''').body
    inference.body=replacement
    return ast.fix_missing_locations(tree)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-file',type=Path,required=True)
    options,forward=parser.parse_known_args()
    if forward and forward[0]=='--': forward=forward[1:]
    source=options.source_file.resolve()
    code=rewrite(source.read_text(encoding='utf-8'))
    sys.path.insert(0,str(source.parent))
    sys.argv=[str(source),*forward]
    namespace=dict(__name__='__main__',__file__=str(source),__package__=None)
    exec(compile(code,str(source),'exec'),namespace)

if __name__=='__main__': main()
