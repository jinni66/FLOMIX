import argparse
import json
import random
import sys
from pathlib import Path
from .data import read_manifest, fingerprint, save_json

def main():
    p = argparse.ArgumentParser(description='Fine-tune YaTC on base_train and select the checkpoint on base_val')
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--dataset', required=True)
    p.add_argument('--pretrained', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--lr', type=float, default=0.0005)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--mfr-mode', choices=['official', 'paper-anonymized'], default='official')
    a = p.parse_args()
    if min(a.epochs, a.batch_size) < 1 or a.workers < 0:
        p.error('epochs/batch-size must be positive; workers must be nonnegative')
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from .model import FlowDataset, create_model
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if a.output.exists() and any((path.name != '.gitkeep' for path in a.output.iterdir())):
        raise ValueError('Use an empty output directory to preserve existing checkpoints')
    frame = read_manifest(a.manifest)
    resolved = frame.pcap_path.map(lambda value: str(Path(value).resolve()))
    if resolved.duplicated().any():
        raise ValueError('PCAP paths overlap across data partitions')
    train = frame[frame.partition == 'base_train']
    val = frame[frame.partition == 'base_val']
    classes = sorted(train.label.unique())
    if train.empty or val.empty or (not set(val.label) <= set(classes)):
        raise ValueError('Invalid base_train/base_val classes')
    model = create_model(classes)
    state = torch.load(a.pretrained, map_location='cpu', weights_only=False)['model']
    target = model.state_dict()
    keep = {k: v for k, v in state.items() if k in target and (not k.startswith('head.'))}
    mismatch = [k for k, v in keep.items() if v.shape != target[k].shape]
    if mismatch:
        raise ValueError('Incompatible pretrained shapes: ' + str(mismatch))
    missing, unexpected = model.load_state_dict(keep, strict=False)
    if any((not k.startswith(('head.', 'fc_norm.')) for k in missing)) or unexpected:
        raise ValueError('Incomplete encoder checkpoint: ' + str(missing))
    model.to(a.device)
    loaders = [DataLoader(FlowDataset(f, classes, a.mfr_mode), batch_size=a.batch_size, shuffle=i == 0, num_workers=a.workers) for i, f in enumerate([train, val])]
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a.epochs)
    criterion = torch.nn.CrossEntropyLoss()
    a.output.mkdir(parents=True, exist_ok=True)
    metadata = {'dataset': a.dataset, 'classes': classes, 'mfr_mode': a.mfr_mode, 'manifest_sha256': fingerprint(a.manifest), 'pretrained_sha256': fingerprint(a.pretrained), 'arguments': {k: str(v) for k, v in vars(a).items()}}
    frame.loc[frame.partition.isin(['base_train', 'base_val']), ['flow_id']].to_csv(a.output / 'training_ids.csv', index=False)
    save_json(a.output / 'training_metadata.json', metadata)
    best = -1
    for epoch in range(a.epochs):
        model.train()
        for x, y in loaders[0]:
            optimizer.zero_grad()
            loss = criterion(model(x.to(a.device)), y.to(a.device))
            loss.backward()
            optimizer.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in loaders[1]:
                pred = model(x.to(a.device)).argmax(1).cpu()
                correct += int((pred == y).sum())
                total += len(y)
        acc = correct / total
        if acc > best:
            best = acc
            torch.save(dict(metadata, model=model.state_dict(), epoch=epoch, base_val_accuracy=acc), a.output / 'best.pt')
        with (a.output / 'history.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'epoch': epoch, 'base_val_accuracy': acc, 'best': best}) + '\n')
        print('epoch={} base_val_accuracy={:.6f} best={:.6f}'.format(epoch, acc, best), flush=True)
        scheduler.step()
if __name__ == '__main__':
    main()
