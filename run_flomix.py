import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
ROOT = Path(__file__).resolve().parent / 'system'
DATASETS = ('Android', 'ustc-tfc-2016', 'app-2023', 'cs-2025', 'cic-2023', 'iscx-vpn-2016')

def prepare_data():
    parser = argparse.ArgumentParser(description='Prepare separated offline data partitions and model-specific features.')
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--manifest', type=Path, help='Existing split manifest to validate and use')
    parser.add_argument('--create-split', action='store_true', help='Explicitly create a NEW split; do not use with existing trained checkpoints')
    parser.add_argument('--pcap-root', type=Path, help='Dataset directory with train/val/test folders')
    parser.add_argument('--feature-type', choices=('statistics', 'cnn', 'etbert', 'all'), default='all')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.create_split and (not args.pcap_root or args.manifest):
        parser.error('--create-split requires --pcap-root and cannot replace an explicit --manifest')
    if not args.create_split and (not args.manifest):
        parser.error('Supply --manifest, or explicitly request --create-split --pcap-root')
    directory = ROOT / 'data/splits' / args.dataset
    validated = directory / 'router_development_manifest_valid.csv'
    raw = directory / 'router_development_manifest.csv' if args.create_split else args.manifest.resolve()
    commands = []
    if args.create_split:
        if raw.exists() and (not args.dry_run):
            parser.error('Split already exists; preserve it before creating a new split')
        commands.append([sys.executable, str(ROOT / 'build/create_router_development_split.py'), '--dataset', args.dataset, '--pcap-root', str(args.pcap_root.resolve()), '--output', str(raw), '--seed', str(args.seed)])
    if raw == validated:
        validated = directory / 'manifest_validated_for_training.csv'
    commands.append([sys.executable, str(ROOT / 'build/validate_flow_manifest.py'), '--dataset', args.dataset, '--manifest', str(raw), '--output', str(validated), '--report', str(directory / 'flow_eligibility_report.csv'), '--workers', str(args.workers)])
    types = ('statistics', 'cnn', 'etbert') if args.feature_type == 'all' else (args.feature_type,)
    for kind in types:
        commands.append([sys.executable, str(ROOT / 'build/build_training_dataset.py'), '--dataset', args.dataset, '--manifest', str(validated), '--feature-type', kind, '--workers', str(args.workers)])
    for cmd in commands:
        if args.dry_run:
            print(shlex.join(cmd))
        else:
            subprocess.run(cmd, cwd=ROOT, check=True)
    print('Validated training/router manifest:', validated)

def train_classifiers():
    parser = argparse.ArgumentParser(description='Train one or all FLOMIX base classifiers from prepared offline datasets.')
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--model', choices=('DT', 'RF', 'XGB', 'CNN', 'ETBERT', 'YATC', 'all'), required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--epochs', type=int, help='Override neural classifier training epochs')
    parser.add_argument('--manifest', type=Path, help='YaTC training split manifest')
    parser.add_argument('--pretrained', type=Path, help='YaTC author pretrained checkpoint')
    parser.add_argument('--batch-size', type=int, default=64, help='YaTC training batch size')
    parser.add_argument('--workers', type=int, default=4, help='YaTC data-loader workers')
    parser.add_argument('--mfr-mode', choices=('official', 'paper-anonymized'), default='official')
    parser.add_argument('--output', type=Path, help='Empty directory for YaTC training artifacts')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error('--epochs must be positive')
    models = ('DT', 'RF', 'XGB', 'CNN', 'ETBERT') if args.model == 'all' else (args.model,)
    for model in models:
        env = dict(os.environ)
        if model in ('DT', 'RF', 'XGB'):
            cmd = [sys.executable, str(ROOT / 'train/train_statistical_model.py'), '--dataset', args.dataset, '--model', model]
        elif model == 'YATC':
            manifest = (args.manifest or ROOT / 'data/splits' / args.dataset / 'router_development_manifest_valid.csv').resolve()
            pretrained = (args.pretrained or ROOT.parent / 'models/yatc/pretrained-model.pth').resolve()
            output = (args.output or ROOT / 'models' / args.dataset / 'yatc').resolve()
            if args.batch_size < 1 or args.workers < 0:
                parser.error('YaTC batch size must be positive and workers nonnegative')
            if not args.dry_run and (not manifest.is_file() or not pretrained.is_file()):
                parser.error('YaTC requires an existing manifest and pretrained checkpoint')
            cmd = [sys.executable, '-m', 'classifier_extender.yatc.train', '--dataset', args.dataset, '--manifest', str(manifest), '--pretrained', str(pretrained), '--output', str(output), '--device', 'cpu' if args.gpu < 0 else 'cuda:' + str(args.gpu), '--batch-size', str(args.batch_size), '--workers', str(args.workers), '--mfr-mode', args.mfr_mode]
            if args.epochs is not None:
                cmd += ['--epochs', str(args.epochs)]
        elif model == 'CNN':
            cmd = [sys.executable, str(ROOT / 'train/train_cnn.py'), '--dataset', args.dataset, '--gpu-index', str(args.gpu)]
            if args.epochs is not None:
                cmd += ['--epochs', str(args.epochs)]
        else:
            env['ETBERT_ROOT'] = str(ROOT.parent / 'ET-BERT')
            env['DATA_ROOT'] = str(ROOT)
            if args.epochs is not None:
                env['ETBERT_EPOCHS_NUM'] = str(args.epochs)
            cmd = ['bash', str(ROOT / 'train/train_etbert.sh'), args.dataset, str(args.gpu)]
        if args.dry_run:
            print(model + ':', shlex.join(cmd))
            if model == 'ETBERT':
                print('  ETBERT_ROOT=' + env['ETBERT_ROOT'], 'DATA_ROOT=' + env['DATA_ROOT'])
        else:
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)

def extend_classifier():
    sys.path.insert(0, str(ROOT))
    from classifier_extender.cli import main as extend
    return extend()

def train_router():
    parser = argparse.ArgumentParser(description='Prepare held-out development inputs and train one FLOMIX router.')
    parser.add_argument('--dataset', required=True, choices=('Android', 'ustc-tfc-2016', 'app-2023', 'cs-2025', 'cic-2023', 'iscx-vpn-2016'))
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--replace-router', action='store_true')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.workers < 1:
        parser.error('Epochs and workers must be positive')
    work = args.work_dir.resolve()
    prepared = work / 'source'
    training = work / 'training'
    commands = [[sys.executable, '-m', 'mlp_main.router.prepare_source', '--dataset', args.dataset, '--manifest', str(args.manifest.resolve()), '--output-dir', str(prepared), '--workers', str(args.workers), '--feature-workers', str(args.workers), '--cnn-gpu', str(args.gpu), '--etbert-gpu', str(args.gpu), '--etbert-root', str(ROOT.parent / 'ET-BERT')], [sys.executable, '-m', 'mlp_main.router.train_reliability_router', '--dataset', args.dataset, '--prepared-source', str(prepared), '--output-dir', str(training), '--hidden', '128,64', '--epochs', str(args.epochs), '--seed', str(args.seed), '--selection-mode', 'highest_accuracy', '--min-accuracy', '0', '--min-macro-f1', '0']]
    if args.dry_run:
        import shlex
        for cmd in commands:
            print(shlex.join(cmd))
        return
    if work.exists():
        parser.error('Use a new --work-dir so a previous trained policy is not overwritten')
    if not args.manifest.is_file():
        parser.error('Missing manifest: ' + str(args.manifest))
    target = ROOT / 'routers' / args.dataset / 'mlp_router.pkl'
    if target.exists() and (not args.replace_router):
        parser.error('Deployment router exists; use --replace-router to preserve and replace it')
    work.mkdir(parents=True)
    for cmd in commands:
        subprocess.run(cmd, cwd=ROOT, check=True)
    package = training / 'router/mlp_router.pkl'
    if not package.is_file():
        raise FileNotFoundError(package)
    target.parent.mkdir(parents=True, exist_ok=True)
    import hashlib
    import json
    from datetime import datetime
    deployment = json.loads((training / 'selection_status.json').read_text(encoding='utf-8'))
    expected = deployment['model_order']
    sys.path.insert(0, str(ROOT))
    from classifier_extender.registry import model_order, load_registry
    if expected != model_order(args.dataset) or deployment.get('extension_models', []) != load_registry(args.dataset)['models']:
        raise RuntimeError('Registry changed during training; deployment cancelled')
    if target.exists():
        old = target.with_name('mlp_router.previous_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.pkl')
        shutil.copy2(target, old)
    pending = target.with_suffix('.pending.pkl')
    shutil.copy2(package, pending)
    pending.replace(target)
    shutil.copy2(training / 'selection_status.json', target.parent / 'selection_status.json')
    print('Router package:', target)

def _inference_command(args):
    return [sys.executable, '-m', 'flomix_runtime.run', '--input-mode', 'pcap', '--dataset', args.dataset, '--partition', 'final_test', '--source-batch', str(args.router_root.resolve()), '--manifest', str(args.manifest.resolve()), '--output-root', str(args.output_root.resolve()), '--run-tag', args.name, '--etbert-root', str((ROOT.parent / 'ET-BERT').resolve()), '--guard-packets', str(args.long_flow_packets), '--guard-model', args.long_flow_model, '--cnn-gpu', '0', '--etbert-gpu', '0', '--replica-gpu', '0', '--cnn-instances', '1', '--etbert-instances', str(args.etbert_instances), '--etbert-min-instances', '1', '--gpu-active-slots', str(args.etbert_instances + 1), '--feature-workers', str(args.feature_workers), '--min-feature-workers', str(args.feature_workers), '--cnn-max-batch', str(args.batch_size), '--etbert-max-batch', str(args.batch_size), '--cnn-batch-wait-ms', '0', '--etbert-batch-wait-ms', '0', '--resource-scheduler', '--resource-latency-first', '--resource-fixed-batch', '--resource-poll-interval-ms', '25', '--etbert-dispatch', 'shared-ready', '--etbert-inline-prep', '--etbert-prefix-parse', '--serialize-gpu-warmup', '--initialization-timeout-s', '1800', '--drain-timeout-s', '600', '--isolate-results', '--pcap-burst-size', '0', '--require-full-test']

def infer():
    parser = argparse.ArgumentParser(description='Run FLOMIX once on a manifest of complete flow PCAPs.')
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--router-root', type=Path, default=ROOT / 'routers')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'outputs/inference')
    parser.add_argument('--name', required=True, help='New output directory name')
    parser.add_argument('--long-flow-packets', type=int, default=200, help='Explicit inference policy; use the threshold saved with your router deployment')
    parser.add_argument('--long-flow-model', choices=('CNN', 'ETBERT'), default='ETBERT')
    parser.add_argument('--etbert-instances', type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument('--feature-workers', type=int, default=4)
    parser.add_argument('--batch-size', type=int, choices=(1, 2, 4, 8, 16, 32, 64, 128), default=1)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.long_flow_packets < 1 or args.feature_workers < 1:
        parser.error('Packet threshold and worker count must be positive')
    if args.name in ('', '.', '..') or '/' in args.name or '\\' in args.name:
        parser.error('--name must be a single directory name')
    cmd = _inference_command(args)
    if args.dry_run:
        print(shlex.join(cmd))
        return
    checkpoint = args.router_root / args.dataset / 'mlp_router.pkl'
    if not checkpoint.is_file():
        parser.error('Missing router: ' + str(checkpoint) + '. See README.md or run_flomix.py train-router.')
    if not args.manifest.is_file():
        parser.error('Missing manifest: ' + str(args.manifest))
    raise SystemExit(subprocess.run(cmd, cwd=ROOT).returncode)

def main():
    commands = {'prepare-data': (prepare_data, 'Prepare data splits and input features'), 'train-classifier': (train_classifiers, 'Train one or all five classifiers'), 'train-router': (train_router, 'Train and calibrate the MLP router'), 'extend-classifier': (extend_classifier, 'Register a classifier and rebuild the router'), 'infer': (infer, 'Classify flow PCAPs with FLOMIX')}
    args = sys.argv[1:]
    if not args or args[0] in ('-h', '--help'):
        parser = argparse.ArgumentParser(description=__doc__, epilog='Use COMMAND --help for detailed arguments.')
        parser.add_argument('command', nargs='?', choices=commands, help='; '.join((name + ': ' + item[1] for name, item in commands.items())))
        parser.print_help()
        return
    if args[0] in commands:
        action = args.pop(0)
    elif args[0].startswith('--'):
        action = 'infer'
    else:
        raise SystemExit('Unknown command: ' + args[0] + '. Use --help.')
    original = sys.argv
    try:
        sys.argv = [original[0] + ' ' + action, *args]
        return commands[action][0]()
    finally:
        sys.argv = original
if __name__ == '__main__':
    main()
