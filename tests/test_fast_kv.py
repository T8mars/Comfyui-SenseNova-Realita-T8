"""CPU tests for the offloaded KV path, including deferred DMA and fallback."""
from __future__ import annotations

from concurrent.futures import Future
from contextlib import nullcontext
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ComfyUI-SenseNova-Realita"), str(ROOT)]
from realita_native.models.kv_cache import KVCache, RUNTIME
from realita_native.models.kv_transfer import KVTransfer


def tensors(length, offset=0, dtype=torch.bfloat16):
    data = torch.arange(length * 6).reshape(1, length, 2, 3) + offset
    return data.to(dtype), (-data - 1).to(dtype)


def joined(pairs):
    return torch.stack([torch.cat(column, dim=1) for column in zip(*pairs)])


class DelayedCopies:
    """Read the source page only when its associated fence is waited on."""
    def __init__(self, storage):
        self.storage = storage
        self.events = []

    def numel(self):
        return self.storage.numel()

    def __getitem__(self, item):
        destination = self.storage[item]

        def enqueue(source, non_blocking):
            assert non_blocking
            fence = Mock()
            fence.synchronize.side_effect = lambda: destination.copy_(source)
            self.events.append(fence)

        return Mock(copy_=enqueue)

    def record_event(self):
        return self.events[-1]


class TransferTests(unittest.TestCase):
    @patch.object(torch.cuda, "Stream", Mock())
    @patch.object(torch.cuda, "stream", lambda stream: nullcontext())
    @patch.object(torch.cuda, "device", lambda device: nullcontext())
    @patch.object(torch.cuda, "current_stream", Mock())
    @patch.object(torch.Tensor, "record_stream", Mock())
    @torch.inference_mode()
    def test_bidirectional_worker_round_trip(self):
        # Real concurrent workers, mock only device-specific operations.
        transfer = KVTransfer(torch.device("cpu"))
        self.addCleanup(transfer.close)
        transfer.PAGE_BYTES = 37
        transfer.WRITE_BYTES = 256
        transfer.pages = [torch.empty(37, dtype=torch.uint8) for _ in range(2)]
        transfer.slots = [torch.empty(256, dtype=torch.uint8) for _ in range(2)]
        for size in (2, 6, 3):
            pairs = [tensors(size, index) for index in range(7)]
            writes = [transfer.store(*pair) for pair in pairs]
            transfer.flush()
            transfer.submit(1, writes)
            self.assertTrue(torch.equal(transfer.take(1), joined(pairs)))

    def test_two_pages_survive_partial_rows_and_multiple_wraps(self):
        pairs = [tensors(3), tensors(1, 250), tensors(8, 100)]
        expected = joined(pairs)
        transfer = KVTransfer.__new__(KVTransfer)
        transfer.PAGE_BYTES = 17  # Split across BF16 values and K/V boundaries.
        transfer.pages = [torch.empty(17, dtype=torch.uint8) for _ in range(2)]
        transfer.fences = [None, None]
        transfer.page = 0
        for _ in range(2):
            actual = torch.empty_like(expected)
            stream = transfer.stream = DelayedCopies(actual.view(-1).view(torch.uint8))
            transfer._stage(pairs, stream)
            for fence in stream.events:
                if not fence.synchronize.called:
                    fence.synchronize()
            self.assertTrue(torch.equal(actual, expected))
            self.assertGreater(len(stream.events), 2)

    def test_unusable_and_oversized_prefixes(self):
        pair = tensors(7)
        self.assertTrue(KVTransfer.eligible([pair, tensors(1)]))
        self.assertFalse(KVTransfer.eligible([]))
        self.assertFalse(KVTransfer.eligible([pair, tensors(1, dtype=torch.float32)]))
        self.assertFalse(KVTransfer.eligible([(pair[0], pair[1][:, :1])]))
        self.assertFalse(KVTransfer.eligible([tuple(t.transpose(2, 3) for t in pair)]))
        with patch.object(KVTransfer, "MAX_BYTES", sum(t.nbytes for t in pair)):
            self.assertTrue(KVTransfer.eligible([pair]))
            self.assertFalse(KVTransfer.eligible([pair, pair]))

    def test_stream_handoff_and_missed_prediction(self):
        transfer = KVTransfer.__new__(KVTransfer)
        transfer.device = torch.device("cpu")
        transfer.worker = Mock()
        compute = Mock()
        with patch.object(torch.cuda, "current_stream", return_value=compute):
            future = transfer.worker.submit.return_value = Future()
            transfer.submit(2, [])
            transfer.worker.submit.assert_called_once_with(transfer._upload, [], compute.record_event.return_value)
            pair, ready = Mock(), Mock()
            future.set_result((pair, ready))
            self.assertIs(transfer.take(2), pair)
            compute.wait_event.assert_called_once_with(ready)
            pair.record_stream.assert_called_once_with(compute)
            transfer.submit(4, [])
            self.assertIsNone(transfer.take(5))
            self.assertIsNone(transfer.take(4))
            self.assertEqual(compute.wait_event.call_count, 1)

    @patch.object(torch.cuda, "stream", lambda stream: nullcontext())
    @patch.object(torch.cuda, "current_stream")
    @patch.object(torch.Tensor, "record_stream")
    def test_deferred_writes_wait_before_recycling_slots(self, record_stream, current_stream):
        transfer = KVTransfer.__new__(KVTransfer)
        transfer.device = torch.device("cpu")
        transfer.download = Mock()
        transfer.WRITE_BYTES = 96
        transfer.slots = [torch.empty(96, dtype=torch.uint8) for _ in range(2)]
        transfer.slot = 0
        transfer.writer = Mock()
        transfer.writes = [None, None]

        def defer(function, *args):
            future = Mock()
            future.result.side_effect = lambda: function(*args)
            return future

        transfer.writer.submit.side_effect = defer
        outputs = []
        for i in range(6):
            outputs.append(transfer.store(*tensors(4, i)))
            if i >= 2:
                self.assertTrue(torch.equal(joined([outputs[i-2]]), joined([tensors(4, i-2)])))
        transfer.flush()
        transfer.flush()
        for i, pair in enumerate(outputs):
            self.assertTrue(torch.equal(joined([pair]), joined([tensors(4, i)])))
        self.assertEqual(transfer.download.record_event.return_value.synchronize.call_count, 6)
        self.assertEqual(record_stream.call_count, 12)
        self.assertEqual(transfer.download.wait_event.call_count, 6)
        self.assertIsNone(transfer.store(*tensors(5)))


class CPUTransfer(KVTransfer):
    """Immediate test double for the upload worker used by the cache."""
    def __init__(self, device):
        self.pending = None
        self.closed = False
        self.writes = []

    def store(self, key, value):
        destination = torch.zeros_like(key), torch.zeros_like(value)
        self.writes.append((destination, (key, value)))
        return destination

    def submit(self, block_idx, pairs):
        assert self.pending is None and not self.closed
        self.pending = block_idx, joined(pairs)

    def take(self, block_idx):
        if self.pending is not None:
            expected, pair = self.pending
            self.pending = None
            if block_idx == expected:
                return pair

    def flush(self):
        for destination, source in self.writes:
            for dst, src in zip(destination, source):
                dst.copy_(src)
        self.writes.clear()

    def close(self):
        self.flush()
        self.closed = True
        self.pending = None


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.cache = KVCache(num_blocks=4, gpu_blocks=1, plan=None, prefetch=True)
        self.addCleanup(self.cache.clear)
        self.prefix = (("global", -1), ("reference", -1))
        for n, key in enumerate(self.prefix):
            self.cache.prepare(key, (), persist=True)
            for block_idx in range(4):
                pair = tensors(n + 1, 100 * n + block_idx)
                self.cache.get_and_update_kv_cache(*pair, block_idx)

    def run_stack(self):
        self.cache.prepare(("noisy", 0), self.prefix, persist=False)
        for i in range(4):
            pair = tensors(4, 440 + i)
            result = self.cache.get_and_update_kv_cache(*pair, i)
            self.assertEqual(result[2:], (3, 7))
            expected = joined([tensors(1, i), tensors(2, 100+i), pair])
            self.assertTrue(torch.equal(torch.stack(result[:2]), expected))

    def test_cpu_and_sp_keep_original_path(self):
        self.run_stack()
        self.assertEqual(self.cache.prefetched_bytes, 0)
        self.assertIsNone(self.cache._transfer)
        with patch.object(RUNTIME, "sp_size", 2):
            cache = KVCache(num_blocks=3, gpu_blocks=1, plan=None, prefetch=True)
            self.assertFalse(cache._prefetch)

    @patch.object(torch.Tensor, "is_cuda", True)
    @patch("realita_native.models.kv_cache.KVTransfer", CPUTransfer)
    def test_prefix_order_counters_and_interrupted_stack(self):
        self.run_stack()
        self.assertEqual(self.cache.prefetched_bytes, 3 * joined([tensors(3)]).nbytes)
        transfer = self.cache._transfer
        self.cache.prepare(("noisy", 1), self.prefix[::-1], persist=False)
        self.cache.get_and_update_kv_cache(*tensors(2), 0)
        self.assertIsNotNone(transfer.pending)
        self.run_stack()
        self.cache.clear()
        self.assertTrue(transfer.closed)
        self.assertIsNone(self.cache._transfer)
        self.assertEqual(self.cache.prefetched_bytes, 6 * joined([tensors(3)]).nbytes)

    @patch.object(torch.Tensor, "is_cuda", True)
    def test_oom_or_unsupported_device_disables_only_prefetch(self):
        for where, error in (("submit", RuntimeError("unavailable")), ("take", torch.OutOfMemoryError())):
            with self.subTest(where=where):
                transfer = self.cache._transfer = CPUTransfer(None)
                self.cache._prefetch = True
                with patch.object(transfer, where, side_effect=error), self.assertLogs(level="WARNING"):
                    self.run_stack()
                self.assertTrue(transfer.closed)
                self.assertFalse(self.cache._prefetch)
                self.assertEqual(self.cache.prefetched_bytes, 0)

    @patch.object(torch.Tensor, "is_cuda", True)
    @patch("realita_native.models.kv_cache.KVTransfer", CPUTransfer)
    def test_flush_before_prefix_reads_and_audio_slicing(self):
        cache = self.cache
        cache.plan = Mock(num_chunks=5)
        cache.plan.fixed_keys.return_value = self.prefix
        cache.plan.cached_history_indices.return_value = []
        cache.plan.recent_audio_indices.return_value = [0]
        cache.plan.chunk_audio_row_slice.return_value = slice(2, 4)
        for entry in (("prompt", 0), ("chunk", 0)):
            cache.prepare(entry, self.prefix, persist=True)
            for i in range(4):
                cache.get_and_update_kv_cache(*tensors(4, i), i)
            self.assertEqual(len(cache._transfer.writes), 3)
            if entry[0] == "prompt":
                cache.prepare(("noisy", 0), self.prefix + (entry,), persist=False)
                for i in range(4):
                    k, v = cache.get_and_update_kv_cache(*tensors(1), i)[:2]
                    self.assertTrue(torch.equal(joined([(k[:, 3:7], v[:, 3:7])]), joined([tensors(4, i)])))
            else:
                cache.finish_chunk(0)
                for i, block in enumerate(cache._buffers):
                    self.assertTrue(torch.equal(joined([block[("audio_chunk", 0)]]), joined([tensors(4, i)])[:, :, 2:]))
            self.assertFalse(cache._transfer.writes)
        self.assertEqual(cache.offloaded_bytes, 6 * joined([tensors(4)]).nbytes)

    @patch.object(torch.Tensor, "is_cuda", True)
    def test_store_failure_keeps_previous_writes_and_current_input(self):
        transfer = self.cache._transfer = CPUTransfer(None)
        self.cache.prepare(("chunk", 0), self.prefix, persist=True)
        self.cache.get_and_update_kv_cache(*tensors(4, 1), 1)
        with patch.object(transfer, "store", side_effect=torch.OutOfMemoryError()), self.assertLogs(level="WARNING"):
            self.cache.get_and_update_kv_cache(*tensors(4, 2), 2)
        for i in (1, 2):
            self.assertTrue(torch.equal(joined([self.cache._buffers[i][("chunk", 0)]]), joined([tensors(4, i)])))
        self.assertFalse(self.cache._prefetch)


if __name__ == "__main__":
    unittest.main()
