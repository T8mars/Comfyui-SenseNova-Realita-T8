"""Stage a single layer's offloaded attention prefix ahead of its consumer."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import torch


class KVTransfer:
    """One device buffer and bounded pinned host pages, independent of depth.

    The compute stream copies the prefetched pair into the regular KV workspaces.
    Its event protects the device buffer until those copies finish. Each host
    page separately waits for its last DMA before the worker refills it.
    """

    PAGE_BYTES = 64 << 20
    MAX_BYTES = 512 << 20
    WRITE_BYTES = 160 << 20

    def __init__(self, device):
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.download = torch.cuda.Stream(device=device)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Realita KV")
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Realita KV save")
        self.pending = None
        self.buffer = None
        self.pages = [None, None]
        self.fences = [None, None]
        self.page = 0
        self.slots = [None, None]
        self.writes = [None, None]
        self.slot = 0

    def store(self, key, value):
        """Enqueue D2H and return CPU placeholders for the next pass only."""
        if (key.device != self.device or value.device != self.device or
                key.nbytes + value.nbytes > self.WRITE_BYTES):
            return None
        key, value = key.contiguous(), value.contiguous()
        index = self.slot
        if self.writes[index] is not None:
            self.writes[index].result()
            self.writes[index] = None
        if self.slots[index] is None:
            self.slots[index] = torch.empty(self.WRITE_BYTES, dtype=torch.uint8, device="cpu", pin_memory=True)
        page = self.slots[index]
        destination = tuple(torch.empty_like(t, device="cpu") for t in (key, value))
        self.download.wait_event(torch.cuda.current_stream(self.device).record_event())
        with torch.cuda.stream(self.download):
            offset = 0
            for tensor in (key, value):
                raw = tensor.detach().view(-1).view(torch.uint8)
                page[offset:offset + raw.numel()].copy_(raw, non_blocking=True)
                raw.record_stream(self.download)
                offset += raw.numel()
            ready = self.download.record_event()
        self.writes[index] = self.writer.submit(self._commit, ready, page, destination)
        self.slot ^= 1
        return destination

    @staticmethod
    @torch.inference_mode()
    def _commit(ready, page, destination):
        ready.synchronize()
        offset = 0
        for tensor in destination:
            raw = tensor.view(-1).view(torch.uint8)
            raw.numpy()[:] = page[offset:offset + raw.numel()].numpy()
            offset += raw.numel()

    def flush(self):
        for index, work in enumerate(self.writes):
            if work is not None:
                work.result()
                self.writes[index] = None

    @classmethod
    def eligible(cls, pairs):
        if not pairs:
            return False
        first = pairs[0][0]
        if first.ndim != 4 or first.shape[0] != 1:
            return False
        total = 0
        for key, value in pairs:
            if key.ndim != 4 or key.shape != value.shape or key.shape[0] != 1 or key.shape[2:] != first.shape[2:]:
                return False
            for tensor in (key, value):
                if tensor.device.type != "cpu" or tensor.dtype != first.dtype or not tensor.is_contiguous():
                    return False
                total += tensor.nbytes
        return 0 < total <= cls.MAX_BYTES

    def submit(self, block_idx, pairs):
        # Event is recorded after consuming the previous upload, not after
        # attention, which never reads the transfer buffer directly.
        consumed = torch.cuda.current_stream(self.device).record_event()
        self.pending = block_idx, self.worker.submit(self._upload, pairs, consumed)

    def _upload(self, pairs, consumed):
        with torch.inference_mode(), torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            self.stream.wait_event(consumed)
            size = sum(k.nbytes for k, _ in pairs) * 2
            if self.buffer is None or self.buffer.numel() < size:
                # Release our previous reference before growing. Round up so
                # that a few extra prompt tokens do not force a new allocation.
                self.buffer = None
                capacity = ((size + self.PAGE_BYTES - 1) // self.PAGE_BYTES) * self.PAGE_BYTES
                self.buffer = torch.empty(capacity, dtype=torch.uint8, device=self.device)
            target = self.buffer[:size]
            # Lay out every key followed by every value. No arithmetic or
            # precision conversion is performed, including on BF16 data.
            self._stage(pairs, target)
            first = pairs[0][0]
            shape = (2, 1, -1, *first.shape[2:])
            return target.view(first.dtype).view(shape), self.stream.record_event()

    def _stage(self, pairs, target):
        offset = 0
        filled = 0
        for column in (0, 1):
            for pair in pairs:
                # NumPy copies these contiguous bytes without enlisting the
                # PyTorch CPU thread pool for each individual cache entry.
                source = pair[column].detach().view(-1).view(torch.uint8).numpy()
                while len(source):
                    if not filled:
                        if self.pages[self.page] is None:
                            self.pages[self.page] = torch.empty(
                                self.PAGE_BYTES, dtype=torch.uint8, device="cpu", pin_memory=True
                            )
                        if self.fences[self.page] is not None:
                            self.fences[self.page].synchronize()
                        page = self.pages[self.page]
                    count = min(len(source), self.PAGE_BYTES - filled)
                    page[filled:filled + count].numpy()[:] = source[:count]
                    filled += count
                    source = source[count:]
                    if filled == self.PAGE_BYTES or offset + filled == target.numel():
                        target[offset:offset + filled].copy_(page[:filled], non_blocking=True)
                        self.fences[self.page] = self.stream.record_event()
                        self.page ^= 1
                        offset += filled
                        filled = 0

    def take(self, block_idx):
        if self.pending is None:
            return None
        expected, work = self.pending
        self.pending = None
        pair, ready = work.result()
        if expected != block_idx:
            return None
        compute = torch.cuda.current_stream(self.device)
        compute.wait_event(ready)
        pair.record_stream(compute)
        return pair

    def close(self):
        self.worker.shutdown(wait=True)
        self.writer.shutdown(wait=True)
        try:
            self.flush()
        finally:
            try:
                self.download.synchronize()
                self.stream.synchronize()
            finally:
                self.pending = self.buffer = None
                self.pages.clear()
                self.slots.clear()
                self.fences.clear()
