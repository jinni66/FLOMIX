import argparse
import json
from pathlib import Path
import subprocess
import sys
from .registry import register, load_registry, model_order, ROOT

def main():
    parser = argparse.ArgumentParser(description='Register a trained classifier and rebuild the FLOMIX router')
    parser.add_argument('--dataset', required=True, choices=('Android', 'ustc-tfc-2016', 'app-2023', 'cs-2025', 'cic-2023', 'iscx-vpn-2016'))
    parser.add_argument('--name')
    parser.add_argument('--kind', choices=('sklearn', 'python'))
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--training-ids', type=Path)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--work-dir', type=Path)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--register-only', action='store_true')
    parser.add_argument('--rebuild', action='store_true', help='Rebuild after an earlier registration without registering twice')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.name and args.name.upper() == 'YATC':
        args.name = 'YATC'
        if args.kind not in (None, 'python'):
            parser.error('YATC uses the Python adapter')
        args.kind = 'python'
        args.checkpoint = args.checkpoint or ROOT / 'models' / args.dataset / 'yatc/best.pt'
        args.training_ids = args.training_ids or args.checkpoint.parent / 'training_ids.csv'
        args.adapter = args.adapter or ROOT / 'classifier_extender/yatc_adapter.py'
    if args.list:
        print(json.dumps(dict(model_order=model_order(args.dataset), extensions=load_registry(args.dataset)['models']), indent=2))
        return
    if args.rebuild and args.register_only:
        parser.error('--rebuild and --register-only are mutually exclusive')
    if not args.rebuild and (not all([args.name, args.kind, args.checkpoint, args.training_ids])):
        parser.error('Registration requires --name, --kind, --checkpoint and --training-ids')
    if not args.rebuild and args.kind == 'python' and (not args.adapter):
        parser.error('Python extensions require --adapter')
    if not args.register_only and (not all([args.manifest, args.work_dir])):
        parser.error('Router rebuilding requires --manifest and a new --work-dir')
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    if args.work_dir and args.work_dir.exists():
        parser.error('--work-dir already exists')
    if args.dry_run:
        print('Register' if not args.rebuild else 'Reuse registration', args.name or '', args.kind or '')
    elif not args.rebuild:
        register(args.dataset, args.name, args.kind, args.checkpoint, args.training_ids, args.adapter)
        print('Classifier registered; the deployed router remains unchanged until rebuilding succeeds.')
    if not args.register_only:
        command = [sys.executable, str(ROOT.parent / 'run_flomix.py'), 'train-router', '--dataset', args.dataset, '--manifest', str(args.manifest.resolve()), '--work-dir', str(args.work_dir.resolve()), '--epochs', str(args.epochs), '--gpu', str(args.gpu), '--replace-router']
        if args.dry_run:
            import shlex
            print(shlex.join(command))
        else:
            subprocess.run(command, cwd=ROOT.parent, check=True)
if __name__ == '__main__':
    main()
