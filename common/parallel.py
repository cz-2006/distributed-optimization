"""持续运行的 spawn 工作进程、同步 Pipe 通信及统一计量。

每次 call 先向全部进程发送请求，再收齐回复；进程启动不计入迭代求解时间。
"""
import multiprocessing as mp
import os
import time
import traceback

import numpy as np
import psutil
from threadpoolctl import threadpool_limits


def numeric_bytes(value):
    """递归统计逻辑数值载荷；不计字符串、pickle 封装和传输协议头。"""
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, (float, int, np.number)):
        # 标量统一按 8 字节记账，不表示 pickle 实际编码长度。
        return 8
    if isinstance(value, (tuple, list)):
        return sum(numeric_bytes(v) for v in value)
    if isinstance(value, dict):
        return sum(numeric_bytes(v) for v in value.values())
    return 0


def _worker(connection, factory, shard):
    """创建本地分片处理器，并在进程存活期间重复处理请求。"""
    try:
        with threadpool_limits(limits=1):
            handler = factory(shard)
            # 首条回复表示初始化完成；协调进程据此结束启动计时。
            connection.send((True, os.getpid()))
            while True:
                request = connection.recv()
                if request is None:
                    break
                start = time.perf_counter()
                answer = handler(request)
                # 本地计算时间不含序列化和发送；通信墙钟由协调进程另计。
                connection.send((True, (answer, time.perf_counter() - start)))
    except EOFError:
        pass
    except BaseException:
        # 将异常栈回传，避免协调进程无限等待一个已经失败的工作进程。
        connection.send((False, traceback.format_exc()))
    finally:
        connection.close()


class Workers:
    """管理 P 个真实工作进程；调用者为额外的协调进程，P=1 时路径相同。

    初始数据分发单独计时，不计入迭代载荷。每个进程仅接收自身分片。
    """

    def __init__(self, factory, shards):
        """按分片启动进程并等待就绪；Windows 和其他平台统一使用 spawn。"""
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
                # 父进程关闭自己不使用的管道端，保证退出时的 EOF 语义正确。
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
        """有界等待回复，区分计算失败和通信超时。"""
        if not connection.poll(60):
            raise TimeoutError("Worker response exceeded 60 seconds")
        ok, answer = connection.recv()
        if not ok:
            raise RuntimeError(answer)
        return answer

    def call(self, request):
        """一次同步请求轮：所有进程收到同一请求，汇总全部回复后返回。"""
        start = time.perf_counter()
        for connection in self.connections:
            connection.send(request)
        # 收取顺序不改变计算的并行性：全部请求已先行发出。
        replies = [self._receive(c) for c in self.connections]
        self.round_seconds += time.perf_counter() - start
        self.rounds += 1
        self.payload_bytes += len(replies) * numeric_bytes(request)
        self.payload_bytes += sum(numeric_bytes(reply) for reply in replies)
        durations = [reply[1] for reply in replies]
        # 各进程计算可能重叠，总和不是墙钟时间；另保存每轮最大值的累计。
        self.worker_seconds += sum(durations)
        self.max_worker_seconds += max(durations)
        self.sample_memory()
        return [reply[0] for reply in replies]

    def sample_memory(self):
        """采样协调与工作进程的 RSS 总和，可能重复计入共享页并漏过瞬时峰值。"""
        total = psutil.Process().memory_info().rss
        for pid in self.pids:
            try:
                total += psutil.Process(pid).memory_info().rss
            except psutil.NoSuchProcess:
                pass
        self.sampled_peak_rss_bytes = max(self.sampled_peak_rss_bytes, total)

    def counters(self):
        """返回当前累计值，用于每个质量检查点的工作量与通信量快照。"""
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
        """先发送正常退出信号；无法及时结束的本轮子进程才强制终止。"""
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
        """允许用 with 保证异常路径也能清理进程。"""
        return self

    def __exit__(self, *_):
        """完成上下文时释放进程和管道，不吞掉求解异常。"""
        self.close()
