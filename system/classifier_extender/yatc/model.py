import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .data import mfr

def create_model(classes):
    import importlib.util
    if 'torch._six' not in sys.modules and importlib.util.find_spec('torch._six') is None:
        import collections.abc
        import types
        shim = types.ModuleType('torch._six')
        shim.container_abcs = collections.abc
        shim.string_classes = (str, bytes)
        shim.int_classes = (int,)
        sys.modules['torch._six'] = shim
    import timm
    if timm.__version__ != '0.3.2':
        raise RuntimeError('YaTC requires timm==0.3.2; install requirements-yatc.txt')
    from .architecture import TraFormer_YaTC
    return TraFormer_YaTC(num_classes=len(classes))

class FlowDataset(Dataset):

    def __init__(self, frame, classes, mode):
        self.rows = frame.to_dict('records')
        self.ids = {name: i for i, name in enumerate(classes)}
        self.mode = mode

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        x = torch.from_numpy(mfr(row['pcap_path'], self.mode)).float().unsqueeze(0) / 127.5 - 1
        return (x, self.ids[row['label']])

class FlowPredictor:

    def __init__(self, checkpoint, dataset, device='cpu'):
        package = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if package.get('dataset') != dataset:
            raise ValueError('YaTC checkpoint dataset does not match the requested dataset')
        self.classes = package['classes']
        if not self.classes or len(self.classes) != len(set(self.classes)):
            raise ValueError('Invalid YaTC class vocabulary')
        self.mode = package['mfr_mode']
        self.device = device
        self.model = create_model(self.classes)
        self.model.load_state_dict(package['model'], strict=True)
        self.model.to(device).eval()

    def predict_flow(self, pcap_path, statistics):
        x = torch.from_numpy(mfr(pcap_path, self.mode)).float().unsqueeze(0).unsqueeze(0) / 127.5 - 1
        with torch.inference_mode():
            index = int(self.model(x.to(self.device)).argmax(dim=1).item())
        return self.classes[index]
