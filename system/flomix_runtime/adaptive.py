import math
import threading
import time


class AdaptiveReadyQueue:


    def __init__(self, context, instances, min_instances):
        self.queue = context.Queue()
        self.pending = context.Value('i', 0)
        self.active = context.Value('i', min_instances)
        self.batch_limit = context.Value('i', 1)
        self.instances = instances
        self.min_instances = min_instances

    def put(self, item):
        if item is None:
            self.queue.put(None)
            return
        with self.pending.get_lock():
            self.pending.value += 1
        try:
            self.queue.put(item)
        except Exception:
            with self.pending.get_lock():
                self.pending.value -= 1
            raise

    def get(self, *args, **kwargs):
        item = self.queue.get(*args, **kwargs)
        if item is not None:
            with self.pending.get_lock():
                self.pending.value -= 1
        return item

    def get_nowait(self):
        return self.get(block=False)

    def cancel_join_thread(self):
        self.queue.cancel_join_thread()

    def close(self):
        self.queue.close()


def choose_batch(pending, active, maximum):
    target = max(1, math.ceil(pending / active))
    return min(maximum, 1 << (target - 1).bit_length())


class AdaptiveController:
    def __init__(self, ready_queue, max_batch, interval=0.25):
        self.ready_queue = ready_queue
        self.max_batch = max_batch
        self.interval = interval
        self.samples = []
        self.stop = threading.Event()

    def __enter__(self):
        self.started = time.perf_counter()
        self.thread = threading.Thread(target=self.run)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def run(self):
        pool = self.ready_queue
        high = low = 0
        while not self.stop.is_set():
            pending = pool.pending.value
            active = pool.active.value
            high = high + 1 if pending >= 8 * active else 0
            low = low + 1 if pending <= active else 0
            if high >= 2 and active < pool.instances:
                active += 1
                high = low = 0
            elif low >= 8 and active > pool.min_instances:
                active -= 1
                high = low = 0
            batch_limit = choose_batch(pending, active, self.max_batch)
            pool.batch_limit.value = batch_limit
            pool.active.value = active
            self.samples.append(dict(Elapsed_s=time.perf_counter()-self.started,
                                     Pending_Flows=pending, Active_Instances=active,
                                     Batch_Limit=batch_limit))
            self.stop.wait(self.interval)
