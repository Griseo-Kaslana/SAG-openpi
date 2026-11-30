from openpi.shared.cuda_latency_benchmark import run_cuda_paired_benchmark


class FakeEvent:
    def __init__(self, elapsed_ms, sync_count):
        self.elapsed_ms = elapsed_ms
        self.sync_count = sync_count

    def record(self):
        pass

    def synchronize(self):
        self.sync_count.append(1)

    def elapsed_time(self, _end):
        return self.elapsed_ms


def test_paired_latency_excludes_warmups_and_records_each_stage():
    events = 0
    device_syncs = []
    event_syncs = []
    calls = []

    def event_factory():
        nonlocal events
        elapsed_ms = (8.0, 0.0, 3.0, 0.0)[events % 4]
        events += 1
        return FakeEvent(elapsed_ms, event_syncs)

    def run(span):
        with span("action"):
            calls.append(1)

    result = run_cuda_paired_benchmark(
        run,
        warmup=2,
        iterations=3,
        stage_names=("action",),
        synchronize=lambda: device_syncs.append(1),
        event_factory=event_factory,
        clock=lambda: 0.0,
    )

    assert len(calls) == len(device_syncs) == len(event_syncs) == 5
    assert result.warmup_count == 2
    assert result.overall.cuda_event_samples_ms == (8.0,) * 3
    assert result.stage_samples_ms["action"] == (3.0,) * 3
