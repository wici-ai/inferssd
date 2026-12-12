# SPDX-License-Identifier: Apache-2.0
"""Immutable page-aligned expert blocks shared by successive denoising steps."""

import errno
import math
import mmap
import weakref

import torch


def _unregister(storage, stream):
    stream.synchronize()
    torch.cuda.check_error(torch.cuda.cudart().cudaHostUnregister(storage.data_ptr()))


class PinnedBlock:
    def __init__(self, templates, nbytes, stream):
        # An independent mapping keeps adjacent registrations page-disjoint and
        # avoids allocator size-class rounding for large, long-lived weight banks.
        mapping = mmap.mmap(-1, nbytes)
        storage = torch.frombuffer(mapping, dtype=torch.uint8)
        status = torch.cuda.cudart().cudaHostRegister(storage.data_ptr(), nbytes, 0)
        if int(status) == 2:  # cudaErrorMemoryAllocation
            raise MemoryError("CUDA could not register host cache pages")
        torch.cuda.check_error(status)
        self.release = weakref.finalize(self, _unregister, storage, stream)
        self.tensors = []
        pos = 0
        for t in templates:
            size = t.numel() * t.element_size()
            self.tensors.append(storage[pos:pos + size].view(t.dtype).view(t.shape))
            pos += size


class PinnedHeadReader:
    def __init__(self, reader, rows):
        self.native = reader
        self.rows = rows
        self.blocks = {}
        self.capacity = None
        self.used = self.hits = 0
        self.copy_stream = None
        self.full = False

    def clear(self):
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        for block in self.blocks.values():
            block.release()
        self.blocks.clear()
        self.copy_stream = self.capacity = None
        self.used = self.hits = 0
        self.full = False
        self.native.clear()

    @property
    def stats(self):
        return dict(self.native.stats, host_capacity_bytes=self.capacity or 0,
                    host_resident_bytes=self.used, host_hits=self.hits)

    def transfer_source(self, layer, base, staging, copy_stream):
        if self.capacity is None:
            self.capacity = self.native.use_direct_host_cache()
        self.copy_stream = copy_stream
        index = layer.host_base + base
        count = len(staging[0])
        key = (index, count)
        if key in self.blocks:
            self.hits += count
            return self.blocks[key].tensors
        payload = sum(t.numel() * t.element_size() for t in staging)
        charge = math.ceil(payload / mmap.PAGESIZE) * mmap.PAGESIZE
        eligible = (self.rows - index) * (payload // count) <= self.capacity
        block = None
        if eligible and not self.full and self.used + charge <= self.capacity and self.native.reserve_pinned(charge):
            try:
                block = PinnedBlock(staging, charge, copy_stream)
            except (MemoryError, torch.cuda.OutOfMemoryError):
                self.full = True
            except OSError as exc:
                if exc.errno != errno.ENOMEM:
                    raise
                self.full = True
            finally:
                self.native.finish_pinned(block is not None)
        src = block.tensors if block is not None else staging
        views = [t.view(torch.uint8).flatten().numpy() for t in src]
        self.native.experts_into(layer.host_base, layer.host_sources, range(base, base + count), views)
        if block is not None:
            self.blocks[key] = block
            self.used += charge
        return src
