"""Persistent spawn workers, synchronous pipes, and numeric payload accounting."""
import multiprocessing as mp
import os
import time
import traceback

import numpy as np
import psutil
from threadpoolctl import threadpool_limits


def numeric_bytes(value):
    """Logical numeric payload; excludes pickle framing, strings and transport headers."""
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, (float, int, np.number)):
        return 8
    if isinstance(value, (tuple, list)):
        return sum(numeric_bytes(v) for v in value)
    if isinstance(value, dict):
        return sum(numeric_bytes(v) for v in value.values())
    return 0


def _worker(connection, factory, shard):
    try:
        with threadpool_limits(limits=1):
            handler = factory(shard)
            connection.send((True, os.getpid()))
            while True:
                request = connection.recv()
                if request is None:
                    break
                start = time.perf_counter()
                answer = handler(request)
                connection.send((True, (answer, time.perf_counter() - start)))
    except EOFError:
        pass
    except BaseException:
        connection.send((False, traceback.format_exc()))
    finally:
        connection.close()


class Workers:
    """P compute processes plus one coordinator, including when P=1.

    Initial data distribution is timed separately and excluded from iterative payload.
    Workers only receive their own shard. No serial emulation is used.
    """

    def __init__(self, factory, shards):
        self.connections, self.processes, self.pids = [], [], []
        self.rounds = self.payload_bytes = 0
        self.worker_seconds = self.max_worker_seconds = self.round_seconds = 0.0
        self.sampled_peak_rss_bytes = 0
        started = time.perf_counter()
        context = mp.get_context("spawn")
        try:
            for shard in shards:
                parent, child = context.Pipe()
                process = context.Process(target=_worker, args=(child, factory, shard))
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
            for connection in self.connections:
                self.pids.append(self._receive(connection))
            self.startup_seconds = time.perf_counter() - started
            self.sample_memory()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _receive(connection):
        if not connection.poll(60):
            raise TimeoutError("Worker response exceeded 60 seconds")
        ok, answer = connection.recv()
        if not ok:
            raise RuntimeError(answer)
        return answer

    def call(self, request):
        start = time.perf_counter()
        for connection in self.connections:
            connection.send(request)
        replies = [self._receive(c) for c in self.connections]
        self.round_seconds += time.perf_counter() - start
        self.rounds += 1
        self.payload_bytes += len(replies) * numeric_bytes(request)
        self.payload_bytes += sum(numeric_bytes(reply) for reply in replies)
        durations = [reply[1] for reply in replies]
        self.worker_seconds += sum(durations)
        self.max_worker_seconds += max(durations)
        self.sample_memory()
        return [reply[0] for reply in replies]

    def sample_memory(self):
        total = psutil.Process().memory_info().rss
        for pid in self.pids:
            try:
                total += psutil.Process(pid).memory_info().rss
            except psutil.NoSuchProcess:
                pass
        self.sampled_peak_rss_bytes = max(self.sampled_peak_rss_bytes, total)

    def counters(self):
        return {
            "sync_rounds": self.rounds,
            "numeric_payload_bytes": self.payload_bytes,
            "worker_compute_seconds_sum": self.worker_seconds,
            "worker_compute_seconds_max_sum": self.max_worker_seconds,
            "round_wall_seconds": self.round_seconds,
            "startup_distribution_seconds": self.startup_seconds,
            "sampled_peak_rss_bytes": self.sampled_peak_rss_bytes,
            "worker_pids": self.pids,
        }

    def close(self):
        for connection in self.connections:
            try:
                connection.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=3)
            if process.is_alive():
                process.terminate()
                process.join(timeout=3)
        for connection in self.connections:
            connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
