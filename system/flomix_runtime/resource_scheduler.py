import time
from .adaptive import AdaptiveController, AdaptiveReadyQueue, choose_batch


class ExpertQueue(AdaptiveReadyQueue):
    def __init__(self, context, instances, min_instances=1):
        super().__init__(context, instances, min_instances)
        self.in_flight = context.Value('i', 0)
        self.seconds_per_flow = context.Value('d', 0)

    def get(self, *args, **kwargs):
        item = super().get(*args, **kwargs)
        if item is not None:
            with self.in_flight.get_lock():
                self.in_flight.value += 1
        return item

    def finish(self, count, elapsed, succeeded):
        if succeeded and count:
            with self.seconds_per_flow.get_lock():
                previous = self.seconds_per_flow.value
                sample = elapsed / count
                self.seconds_per_flow.value = 0.8 * previous + 0.2 * sample if previous else sample
        with self.in_flight.get_lock():
            self.in_flight.value -= count


def allocate_workers(pending, service, limits, budget, minimums=None, *, flows_per_worker=4):
    active = dict(minimums) if minimums is not None else {name: 1 for name in limits}
    for _ in range(budget - sum(active.values())):
        eligible = [name for name in active if active[name] < limits[name]
                    and pending[name] >= flows_per_worker * active[name]]
        if not eligible:
            break
        name = max(eligible, key=lambda n: (pending[n] * service[n] / (active[n] * (active[n] + 1)), n))
        active[name] += 1
    return active


def active_worker_seconds(samples, name, start, end, initial_workers):

    cursor = start
    workers = initial_workers
    total = 0.0
    for row in samples:
        if row['Expert'] != name:
            continue
        stamp = row['Elapsed_s']
        if stamp >= end:
            break
        if stamp > cursor:
            total += workers * (stamp - cursor)
            cursor = stamp
        workers = row['Active_Instances']
    return total + workers * (end - cursor)


class ResourceController(AdaptiveController):
    def __init__(self, router_pool, pools, slots, max_batch, interval=0.25, *,
                 cnn_max_batch=1, fixed_batch=False, latency_first=False, fixed_allocation=None,
                 measure_poll_cpu=False):
        super().__init__(pools['ETBERT'], max_batch, interval)
        self.router_pool = router_pool
        self.pools = pools
        self.slots = slots
        self.batch_caps = {'CNN': cnn_max_batch, 'ETBERT': max_batch}
        self.fixed_batch = fixed_batch or latency_first
        self.latency_first = latency_first
        self.fixed_allocation = fixed_allocation
        self.measure_poll_cpu = measure_poll_cpu
        if fixed_allocation is not None:
            for name, count in fixed_allocation.items():
                pools[name].active.value = count
        if self.fixed_batch:
            for name, pool in pools.items():
                pool.batch_limit.value = self.batch_caps[name]

    def run(self):
        gpu_pools = {name: self.pools[name] for name in ('CNN', 'ETBERT')}
        limits = {name: pool.instances for name, pool in gpu_pools.items()}
        minimums = {name: pool.min_instances for name, pool in gpu_pools.items()}
        last_target, stable_since = None, 0.0
        stable = 0
        router_high = router_low = 0
        while not self.stop.is_set():
            if self.measure_poll_cpu:
                poll_elapsed = time.perf_counter() - self.started
                poll_cpu_started = time.thread_time()
            router = self.router_pool
            queued_router = router.pending.value
            active_router = router.active.value
            if active_router > router.min_instances or active_router < router.instances:
                router_high = router_high + 1 if queued_router >= 4 * active_router else 0
                router_low = router_low + 1 if queued_router <= active_router else 0
                if router_high * self.interval >= 0.5 and active_router < router.instances:
                    router.active.value = min(router.instances, active_router + 2)
                    router_high = router_low = 0
                elif router_low * self.interval >= 2.0 and active_router > router.min_instances:
                    router.active.value = max(router.min_instances, active_router - 1)
                    router_high = router_low = 0
            queued = {name: pool.pending.value for name, pool in gpu_pools.items()}
            service = {name: pool.seconds_per_flow.value or .005
                       for name, pool in gpu_pools.items()}
            target = self.fixed_allocation
            if target is None:
                target = allocate_workers(queued, service, limits, self.slots, minimums,
                                          flows_per_worker=2 if self.latency_first else 4)
            now = time.perf_counter()
            if target != last_target:
                stable_since = now
            stable = stable + 1 if target == last_target else 1
            last_target = target
            apply_target = stable >= 2
            if self.latency_first:

                has_increase = any(target[name] > pool.active.value for name, pool in gpu_pools.items())
                apply_target = has_increase or now - stable_since >= 0.5
            if apply_target:
                for name, pool in gpu_pools.items():
                    pool.active.value = target[name]
            if not self.fixed_batch:
                for name, pool in gpu_pools.items():
                    pool.batch_limit.value = choose_batch(queued[name], pool.active.value, self.batch_caps[name])
            router_sample = dict(Elapsed_s=time.perf_counter()-self.started, Expert='Router',
                                 Queued_Flows=queued_router, Active_Instances=router.active.value)
            self.samples.append(router_sample)
            for name, pool in self.pools.items():
                self.samples.append(dict(Elapsed_s=time.perf_counter()-self.started, Expert=name,
                    Queued_Flows=pool.pending.value, In_Flight_Flows=pool.in_flight.value,
                    Active_Instances=pool.active.value, Batch_Limit=pool.batch_limit.value,
                    Seconds_Per_Flow=pool.seconds_per_flow.value))
            if self.measure_poll_cpu:
                router_sample.update(Poll_Start_Elapsed_s=poll_elapsed,
                                     Poll_CPU_s=time.thread_time()-poll_cpu_started)
            self.stop.wait(self.interval)
