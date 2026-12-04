import pandas as pd


def load_reference(path, index, labels):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = ['flow_id', 'label', 'pred', 'model']
    if (not set(required) <= set(frame) or frame.flow_id.duplicated().any() or
            set(frame.flow_id) != set(index) or
            not frame.label.eq(frame.flow_id.map(labels)).all() or
            not frame.model.isin(['DT', 'RF', 'XGB', 'CNN', 'ETBERT']).all()):
        raise ValueError('Frozen reference population, labels or model schema mismatch')
    return frame[required].set_index('flow_id')


def compare(predictions, reference):
    expected = reference.loc[predictions.flow_id]
    route_bad = predictions.model.to_numpy(str) != expected.model.to_numpy(str)
    label_bad = predictions.pred.to_numpy(str) != expected.pred.to_numpy(str)
    bad = route_bad | label_bad
    differences = predictions.loc[bad, ['flow_id', 'model', 'pred']].copy()
    differences['reference_model'] = expected.model.to_numpy(str)[bad]
    differences['reference_pred'] = expected.pred.to_numpy(str)[bad]
    return dict(Routing_Reference_Mismatches=int(route_bad.sum()),
                Prediction_Reference_Mismatches=int(label_bad.sum()),
                Exact_Reference_Preserved=not bool(bad.any())), differences
