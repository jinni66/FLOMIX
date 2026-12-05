import os
import time
import traceback

from .registry import ClassifierAdapter


def serve(spec, dataset, incoming, results, ready):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    worker = spec['name'] + '_0'
    try:
        adapter = ClassifierAdapter(spec, dataset)
        ready.put(dict(type='ready', worker=worker))
    except BaseException:
        ready.put(dict(type='fatal', worker=worker, error=traceback.format_exc()))
        return
    while True:
        task = incoming.get()
        if task is None:
            return
        started = time.perf_counter()
        try:
            value = adapter.predict_flow(task['pcap_path'], task['statistics'])
            ended = time.perf_counter()
            task = dict(task)
            task.pop('statistics', None)
            results.put(dict(task, type='prediction', pred=value, expert_started_s=started,
                             model_input_ready_s=started, model_label_ready_s=ended,
                             result_published_s=time.perf_counter(), expert_instance=0,
                             Model_Inference_Latency_ms=(ended-started)*1000))
        except BaseException:
            results.put(dict(type='error', flow_id=task['flow_id'], error=traceback.format_exc()))
