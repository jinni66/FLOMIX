from classifier_extender.yatc.model import FlowPredictor


def load(checkpoint, dataset, device='cpu'):
    return FlowPredictor(checkpoint, dataset=dataset, device=device)
