import os
import torch
import torch.distributed as dist
import time
import numpy as np
from .model_tp_cuda import (
    cuda_host_register,
    cuda_host_unregister,
    cuda_host_get_device_pointer,
    cuda_device_get_attribute,
    CUDA_HOST_REGISTER_PORTABLE,
    CUDA_HOST_REGISTER_MAPPED,
    CUDA_DEV_ATTR_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM,
)
from ..ext import exllamav3_ext as ext
from multiprocessing import shared_memory
from ..util import log_tp

GLOBALS_SIZE = 128*1024
SHBUF_SIZE = 16 * 1024 ** 2
_nccl_fp32 = os.environ.get("EXL3_TP_NCCL_FP32", "0") != "0"
_direct_ar_env = os.environ.get("EXL3_TP_DIRECT_AR", "1") != "0"
_fused_ar_norm_env = os.environ.get("EXL3_TP_FUSED_AR_NORM", "1") != "0"
_no_fp16_wire_env = os.environ.get("EXL3_TP_NO_FP16_WIRE", "0") != "0"
# TP measurement switches for the kernel-budget analysis, evaluated once at module import,
# all default OFF. With all three off, TPBackendNative is the production path unchanged.
# EXL3_TP_NO_REDUCE=1: skip both all_reduce and fwd_barrier and pass the local partial
#     through in place. The output is numerically WRONG; measurement runs only. Announced
#     loudly at import (every rank process prints on module load).
# EXL3_TP_NO_BARRIER=1: skip fwd_barrier only, the reductions stay.
# EXL3_TP_COUNT=1: count all_reduce and fwd_barrier calls per rank process and log one
#     line with the counters every _tp_count_window forward passes, then reset them. The
#     step tick is the existing per-pass end_cpu_reduce_jobs hook; a draft (MTP) pass is
#     one pass too, so the line counts dispatched passes, not accepted tokens.
_tp_no_reduce = os.environ.get("EXL3_TP_NO_REDUCE", "0") != "0"
_tp_no_barrier = os.environ.get("EXL3_TP_NO_BARRIER", "0") != "0"
_tp_count = os.environ.get("EXL3_TP_COUNT", "0") != "0"
_tp_count_window = 200
# EXL3_TP_RCCL_MIN_KB=<n>: native backend only. All-reduces and broadcasts of at least n KiB (prefill-sized payloads) go through a
# torch.distributed NCCL/RCCL process group the GPU ranks join at startup instead of the CPU-assisted reduce, which
# tops out near 10 GB/s on three PCIe5 GPUs where the library's ring reaches ~30 GB/s. 0 (default) = off: every
# reduce stays native. Smaller reduces (decode) always stay native. Not bit-identical: the ring sums fp16 payloads
# in fp16 across ranks (the CPU path accumulates in fp32 and rounds once); fp32 payloads go over a bf16 wire like
# the CPU path unless EXL3_TP_NCCL_FP32=1
_tp_rccl_min = int(os.environ.get("EXL3_TP_RCCL_MIN_KB", "0")) * 1024

if _tp_no_reduce or _tp_no_barrier or _tp_count:
    _tp_active = []
    if _tp_no_reduce:
        _tp_active.append("EXL3_TP_NO_REDUCE=1 -> all_reduce and fwd_barrier are SKIPPED, "
                          "OUTPUT IS NUMERICALLY WRONG, MEASUREMENT RUN ONLY")
    if _tp_no_barrier:
        _tp_active.append("EXL3_TP_NO_BARRIER=1 -> fwd_barrier skipped")
    if _tp_count:
        _tp_active.append(f"EXL3_TP_COUNT=1 -> collective counters logged every {_tp_count_window} passes")
    print(" !! TP measurement switch ACTIVE: " + "; ".join(_tp_active), flush = True)
# 17 slots (16 devices + accumulator) x 2MB: 8 ring stages of the 256KB reduce chunk size
SHBUF_SIZE_R = 17 * 8 * 256 * 1024
SHBUF_SIZE_S = 16 * 1024
SHBUF_SIZE_LL = 16 * 1024
# Direct GPU-SHM ring: 8 slots x 128KB per participating rank (must match DIRECT_REDUCE_* in context.cuh)
DIRECT_REDUCE_SLOTS = 8
DIRECT_REDUCE_SLOT_BYTES = 128 * 1024
# MAX_CPU_REDUCE = SHBUF_SIZE_R // 17 // 256 * 256

class TPBackend:

    def __init__(self):
        pass

    def close(self):
        pass

    def fwd_barrier(self):
        raise NotImplementedError()

    def supports_fused_ar_rmsnorm(self, x: torch.Tensor) -> bool:
        return False

    def can_direct_all_reduce(self, tensor: torch.Tensor) -> bool:
        return False

    def arm_defer_all_reduce(self, armed: bool):
        pass

    def try_defer_all_reduce(self, tensor: torch.Tensor, contribution: bool) -> bool:
        return False

    def take_deferred_all_reduce(self):
        return None


class TPBackendNull(TPBackend):
    """
    Collective-free stand-in used by Model.warmup() in TP mode: every rank walks its module list
    on its own and compiles/tunes its kernels concurrently with the others, never waiting in a
    collective (a rank cold-compiling Triton kernels can hold a real reduce past its sync deadline).
    Reductions leave the local partial sums in place and the output gather leaves the output
    buffer untouched: the values are garbage but finite, which is all a warmup pass needs.
    """

    def close(self):
        pass

    def fwd_barrier(self):
        pass

    def broadcast(self, tensor: torch.Tensor, src_device: int):
        pass

    def all_reduce(self, tensor: torch.Tensor, contribution: bool = True):
        pass

    def gather(self, tensor, out_tensor, gather_devices, output_device, ldims):
        pass

    def gather_small(self, tensor, out_tensor, gather_devices, output_device, ldims):
        pass

    def run_cpu_reduce_jobs(self):
        pass

    def end_cpu_reduce_jobs(self):
        pass


class TPBackendNCCL(TPBackend):

    def __init__(
        self,
        device: int,
        active_devices: list[int],
        output_device: int,
        init_method: str,
        master: bool,
        uuid: str,
        shbuf_size: int = SHBUF_SIZE,
    ):
        """
        NCCL-backed tensor-parallel communication backend.

        CUDA worker processes join a torch.distributed NCCL process group for barriers and all-reduce operations.
        The CPU helper process skips NCCL initialization. Operations not currently implemented directly with NCCL,
        such as broadcast and gather variants, delegate to a native shared-memory fallback backend so the rest of
        the TP code can use one backend interface.
        """
        self.device = device
        if device < 0:
            log_tp(device, f"NCCL init: skip CPU process")
            return

        self.active_devices = active_devices
        self.world_size = len(active_devices)
        self.rank = active_devices.index(device)

        log_tp(device, f"NCCL init: world_size {self.world_size}, rank {self.rank}, device {device}, init_method {init_method}")
        print(f" -- NCCL init: world_size {self.world_size}, rank {self.rank}, device {device}, init_method {init_method}")
        dist.init_process_group(
            "nccl",
            rank = self.rank,
            world_size = self.world_size,
            init_method = init_method,
        )
        self.mp_warmup_nccl(device)
        self.fallback = TPBackendNative(
            device,
            active_devices,
            output_device,
            init_method,
            master,
            uuid,
            shbuf_size
        )


    def mp_warmup_nccl(self, device):
        """
        NCCL does lazy initialization which causes the first reduction operation to take an exceedingly long time
        (20+ seconds). This seems to lead to race conditions or timeouts if it happens during a forward pass. Called
        by TP loader as soon as processes are spawned and process group is initialized.
        """
        print(f" -- NCCL warmup, device {device}, please wait...")
        x = torch.ones((6,), device = device)
        dist.all_reduce(x)
        print(f" -- Finished NCCL warmup, device {device}")


    def close(self):
        if self.device < 0:
            log_tp(self.device, f"NCCL close: skip CPU process")
            return

        dist.barrier()
        self.fallback.close()
        dist.destroy_process_group()


    def fwd_barrier(self):
        dist.barrier()


    def broadcast(self, tensor: torch.Tensor, src_device: int):
        self.fallback.broadcast(tensor, src_device)
        # src_rank = self.active_devices.index(src_device)
        # dist.broadcast(tensor, src = src_rank)


    def all_reduce(self, tensor: torch.Tensor, contribution: bool = True):
        # fp32 payloads normally go over a bf16 wire like the native backend; EXL3_TP_NCCL_FP32=1
        # reduces them in fp32 (A/B testing of the wire rounding)
        if tensor.dtype == torch.float32 and not _nccl_fp32:
            temp = tensor.to(torch.bfloat16)
            dist.all_reduce(temp, async_op = False)
            temp = temp.to(torch.float32)
            tensor.copy_(temp)
        else:
            dist.all_reduce(tensor, async_op = False)


    def gather(
        self,
        tensor: torch.Tensor,
        out_tensor: torch.Tensor | None,
        gather_devices: torch.Tensor | None,
        out_device: int,
        ldims: list[int]
    ):
        self.fallback.gather(tensor, out_tensor, gather_devices, out_device, ldims)

        # dst_rank = self.active_devices.index(out_device)
        # d_ldims = [0] * (max(self.active_devices) + 1)
        # for d, m in zip(gather_devices, ldims):
        #     d_ldims[d] = m
        # ldims = [d_ldims[d] for d in self.active_devices]
        #
        # if self.rank == dst_rank:
        #     od = 0
        #     for src, ldim in enumerate(ldims):
        #         if ldim == 0:
        #             continue
        #         out_slice = out_tensor[..., od : od + ldim]
        #         od += ldim
        #         if src == self.rank:
        #             out_slice.copy(tensor)
        #         else:
        #             # print(f"rank {self.rank} recv {out_slice.shape[-1]} from {src}")
        #             rbuf = torch.empty_like(out_slice)
        #             dist.recv(rbuf, src = src)
        #             out_slice.copy_(rbuf)
        # elif tensor.shape[-1] > 0:
        #     # print(f"rank {self.rank} send {tensor.shape[-1]} to {dst_rank}")
        #     dist.send(tensor, dst = dst_rank)


    def gather_small(
        self,
        tensor: torch.Tensor,
        out_tensor: torch.Tensor | None,
        gather_devices: torch.Tensor | None,
        out_device: int,
        ldims: list[int]
    ):
        self.fallback.gather_small(tensor, out_tensor, gather_devices, out_device, ldims)


    def run_cpu_reduce_jobs(self):
        pass


    def end_cpu_reduce_jobs(self):
        pass


class TPBackendNative(TPBackend):

    def __init__(
        self,
        device: int,
        active_devices: list[int],
        output_device: int,
        init_method: str,
        master: bool,
        uuid: str,
        shbuf_size: int = SHBUF_SIZE,
        cpu: bool = False
    ):
        """
        Native shared-memory tensor-parallel communication backend.

        The master process creates five named shared-memory regions and all other workers open them by UUID:
        G stores global synchronization state for the custom process-group primitives, B is the main bulk transfer
        buffer for large broadcast/gather payloads, R is reserved for CPU-assisted all-reduce staging, and S is a
        small buffer for tiny gathers. LL is dedicated to low-latency broadcasts so consumers can acknowledge and
        exit without blocking other collectives. CUDA workers register these buffers as pinned host memory.

        all_reduce() currently routes through pg_all_reduce_cpu(): GPU workers publish their contributions into the
        R buffer, a designated CPU helper performs the reduction over host memory, and workers copy the reduced
        result back. This avoids relying on NCCL for the native backend, at the cost of PCIe traffic and CPU work.
        """

        self.uuid = uuid
        self.shm_g_name = uuid + "_g"
        self.shm_b_name = uuid + "_b"
        self.shm_r_name = uuid + "_r"
        self.shm_s_name = uuid + "_s"
        self.shm_ll_name = uuid + "_ll"
        self.shm_d_name = uuid + "_d"
        self.device = device
        self.max_num_devices = max(active_devices) + 1
        self.active_devices = active_devices
        self.sorted_devices = sorted(active_devices)
        self.world_size = len(active_devices)
        self.rank = self.sorted_devices.index(device) if device >= 0 else -1
        self.shbuf_size = shbuf_size
        self.master = master
        self.cpu = cpu
        self.cpu_is_pinned = False
        self.rccl = False
        if not cpu and device >= 0 and _tp_rccl_min > 0:
            self.rccl = True
            rank = active_devices.index(device)
            log_tp(device, f"RCCL init (all-reduces >= {_tp_rccl_min} bytes): world_size {len(active_devices)}, rank {rank}")
            dist.init_process_group(
                "nccl",
                rank = rank,
                world_size = len(active_devices),
                init_method = init_method,
                device_id = torch.device(f"cuda:{device}"),
            )
            # The first collective initializes the communicator lazily (slow): do it here, outside any forward pass
            x = torch.ones((8,), device = device)
            dist.all_reduce(x)
            torch.cuda.synchronize(device)
            log_tp(device, f"RCCL ready")
        # EXL3_TP_COUNT call counters, per rank process (see the flags at module top)
        self._cnt_all_reduce = 0
        self._cnt_fwd_barrier = 0
        self._cnt_steps = 0

        # Direct GPU-SHM decode all-reduce bypasses the CPU helper process for small world sizes:
        # for 2 GPUs each GPU reads/writes 1x payload (same PCIe traffic, zero CPU hop); for 3-4 GPUs
        # direct all-to-all still wins at small decode vectors before fan-in favors the CPU helper.
        if _direct_ar_env and self.world_size == 2:
            self.direct_max_wire = DIRECT_REDUCE_SLOT_BYTES
        elif _direct_ar_env and self.world_size == 3:
            self.direct_max_wire = 16 * 1024
        elif _direct_ar_env and self.world_size == 4:
            self.direct_max_wire = 8 * 1024
        else:
            self.direct_max_wire = 0
        self.direct_stage = 0
        self._defer_collect = False
        self._deferred_collect = None

        size_g = GLOBALS_SIZE
        size_b = self.shbuf_size
        size_r = SHBUF_SIZE_R
        size_s = SHBUF_SIZE_S
        size_ll = SHBUF_SIZE_LL
        size_d = self.world_size * DIRECT_REDUCE_SLOTS * DIRECT_REDUCE_SLOT_BYTES if self.direct_max_wire > 0 else 0

        if master:
            log_tp(device, f"Creating SHMs")
            self.shm_g = shared_memory.SharedMemory(create = True, size = size_g, name = self.shm_g_name)
            log_tp(device, f"Created SHM: {self.shm_g_name}, {size_g} bytes")
            self.shm_b = shared_memory.SharedMemory(create = True, size = size_b, name = self.shm_b_name)
            log_tp(device, f"Created SHM: {self.shm_b_name}, {size_b} bytes")
            self.shm_r = shared_memory.SharedMemory(create = True, size = size_r, name = self.shm_r_name)
            log_tp(device, f"Created SHM: {self.shm_r_name}, {size_r} bytes")
            self.shm_s = shared_memory.SharedMemory(create = True, size = size_s, name = self.shm_s_name)
            log_tp(device, f"Created SHM: {self.shm_s_name}, {size_s} bytes")
            self.shm_ll = shared_memory.SharedMemory(create = True, size = size_ll, name = self.shm_ll_name)
            log_tp(device, f"Created SHM: {self.shm_ll_name}, {size_ll} bytes")
            self.shm_d = shared_memory.SharedMemory(create = True, size = size_d, name = self.shm_d_name) if size_d else None
            if self.shm_d is not None:
                log_tp(device, f"Created SHM: {self.shm_d_name}, {size_d} bytes")
            self.buf_g = np.ndarray((size_g,), dtype = np.uint8, buffer = self.shm_g.buf)
            self.buf_b = np.ndarray((size_b,), dtype = np.uint8, buffer = self.shm_b.buf)
            self.buf_r = np.ndarray((size_r,), dtype = np.uint8, buffer = self.shm_r.buf)
            self.buf_s = np.ndarray((size_s,), dtype = np.uint8, buffer = self.shm_s.buf)
            self.buf_ll = np.ndarray((size_ll,), dtype = np.uint8, buffer = self.shm_ll.buf)
            self.buf_g[:] = 0
            self.buf_b[: size_b: 4096] = 0
            self.buf_r[:] = 0
            self.buf_s[:] = 0
            self.buf_ll[:] = 0
            if self.shm_d is not None:
                self.buf_d = np.ndarray((size_d,), dtype = np.uint8, buffer = self.shm_d.buf)
                self.buf_d[:] = 0
        else:
            self.shm_g = None
            self.shm_b = None
            self.shm_r = None
            self.shm_s = None
            self.shm_ll = None
            self.shm_d = None
            deadline = time.time() + 15
            log_tp(device, f"Opening SHMs")
            first_fnf = True
            while True:
                try:
                    if self.shm_g is None:
                        self.shm_g = shared_memory.SharedMemory(name = self.shm_g_name)
                        log_tp(device, f"Opened SHM {self.shm_g_name}")
                    if self.shm_b is None:
                        self.shm_b = shared_memory.SharedMemory(name = self.shm_b_name)
                        log_tp(device, f"Opened SHM {self.shm_b_name}")
                    if self.shm_r is None:
                        self.shm_r = shared_memory.SharedMemory(name = self.shm_r_name)
                        log_tp(device, f"Opened SHM {self.shm_r_name}")
                    if self.shm_s is None:
                        self.shm_s = shared_memory.SharedMemory(name = self.shm_s_name)
                        log_tp(device, f"Opened SHM {self.shm_s_name}")
                    if self.shm_ll is None:
                        self.shm_ll = shared_memory.SharedMemory(name = self.shm_ll_name)
                        log_tp(device, f"Opened SHM {self.shm_ll_name}")
                    if size_d and self.shm_d is None:
                        self.shm_d = shared_memory.SharedMemory(name = self.shm_d_name)
                        log_tp(device, f"Opened SHM {self.shm_d_name}")
                    break
                except (FileNotFoundError, ValueError):
                    # ValueError ("cannot mmap an empty file"): the master has created the name but not sized it yet
                    if first_fnf:
                        log_tp(device, f"Waiting for SHM to appear")
                        first_fnf = False
                    if time.time() > deadline:
                        log_tp(device, f"Timeout opening SHM")
                        raise TimeoutError("Timeout waiting for master process to create SHM")
                    time.sleep(0.05)

        # Create local tensors/flags
        if self.device >= 0:
            self.abort_flag = torch.zeros((1,), device = self.device, dtype = torch.int)
        else:
            self.abort_flag = None

        # Create pinned, shared tensors
        def get_local_tensor(shm_buf, _buffer_size):
            np_view = np.ndarray(
                shape = (_buffer_size,),
                dtype = np.uint8,
                buffer = shm_buf,
                offset = 0,
            )
            return torch.as_tensor(np_view)
        self.tensor_g = get_local_tensor(self.shm_g.buf, size_g)
        self.tensor_b = get_local_tensor(self.shm_b.buf, size_b)
        self.tensor_r = get_local_tensor(self.shm_r.buf, size_r)
        self.tensor_s = get_local_tensor(self.shm_s.buf, size_s)
        self.tensor_ll = get_local_tensor(self.shm_ll.buf, size_ll)
        self.tensor_d = get_local_tensor(self.shm_d.buf, size_d) if self.shm_d is not None else None
        self.ptr_g = self.tensor_g.data_ptr()
        self.ptr_b = self.tensor_b.data_ptr()
        self.ptr_r = self.tensor_r.data_ptr()
        self.ptr_s = self.tensor_s.data_ptr()
        self.ptr_ll = self.tensor_ll.data_ptr()
        self.ptr_d = self.tensor_d.data_ptr() if self.tensor_d is not None else 0
        # Register the shared regions as pinned, mapped host memory and get the device-side aliases to pass to
        # kernels. On Linux desktop the alias equals the host pointer, but under WDDM (native Windows, and
        # potentially WSL2) the host pointer is not directly usable in kernels and the alias must be used instead.
        # The CPU helper process keeps the host pointers; it never launches kernels.
        self.dev_g = self.ptr_g
        self.dev_b = self.ptr_b
        self.dev_r = self.ptr_r
        self.dev_s = self.ptr_s
        self.dev_ll = self.ptr_ll
        self.dev_d = self.ptr_d
        if not self.cpu:
            def register(name, ptr, nbytes):
                log_tp(device, f"Host register {name}")
                cuda_host_register(ptr, nbytes, flags = CUDA_HOST_REGISTER_PORTABLE | CUDA_HOST_REGISTER_MAPPED)
                try:
                    dev_ptr = cuda_host_get_device_pointer(ptr)
                except RuntimeError as e:
                    raise RuntimeError(
                        f"Tensor-parallel shared buffer {name} ({nbytes} bytes) was pinned but could not be mapped "
                        f"for GPU access. The native TP collectives require GPU-mappable shared host memory, which "
                        f"this platform/driver does not provide for this region."
                    ) from e
                if dev_ptr != ptr:
                    log_tp(device, f"Host register {name}: device alias {hex(dev_ptr)} != host ptr {hex(ptr)}")
                return dev_ptr

            if self.device >= 0:
                attr = cuda_device_get_attribute(CUDA_DEV_ATTR_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM, self.device)
                log_tp(device, f"canUseHostPointerForRegisteredMem = {attr}")

            self.dev_g = register("G", self.ptr_g, self.tensor_g.numel())
            self.dev_b = register("B", self.ptr_b, self.tensor_b.numel())
            self.dev_r = register("R", self.ptr_r, self.tensor_r.numel())
            self.dev_s = register("S", self.ptr_s, self.tensor_s.numel())
            self.dev_ll = register("LL", self.ptr_ll, self.tensor_ll.numel())
            if self.tensor_d is not None:
                self.dev_d = register("D", self.ptr_d, self.tensor_d.numel())

        # Init global context
        if master:
            log_tp(device, f"Initializing global context")
            ext.pg_init_context(self.ptr_g)



    def close(self):
        if self.rccl:
            dist.destroy_process_group()
            self.rccl = False

        if not self.cpu:
            log_tp(self.device, f"Host unregister G")
            cuda_host_unregister(self.ptr_g)
            log_tp(self.device, f"Host unregister B")
            cuda_host_unregister(self.ptr_b)
            log_tp(self.device, f"Host unregister R")
            cuda_host_unregister(self.ptr_r)
            log_tp(self.device, f"Host unregister S")
            cuda_host_unregister(self.ptr_s)
            log_tp(self.device, f"Host unregister LL")
            cuda_host_unregister(self.ptr_ll)
            if self.tensor_d is not None:
                log_tp(self.device, f"Host unregister D")
                cuda_host_unregister(self.ptr_d)
        self.shm_g.close()
        log_tp(self.device, f"Closed {self.shm_g_name}")
        self.shm_b.close()
        log_tp(self.device, f"Closed {self.shm_b_name}")
        self.shm_r.close()
        log_tp(self.device, f"Closed {self.shm_r_name}")
        self.shm_s.close()
        log_tp(self.device, f"Closed {self.shm_s_name}")
        self.shm_ll.close()
        log_tp(self.device, f"Closed {self.shm_ll_name}")
        if self.shm_d is not None:
            self.shm_d.close()
            log_tp(self.device, f"Closed {self.shm_d_name}")
        if self.master:
            log_tp(self.device, f"Master unlink G")
            self.shm_g.unlink()
            log_tp(self.device, f"Master unlink B")
            self.shm_b.unlink()
            log_tp(self.device, f"Master unlink R")
            self.shm_r.unlink()
            log_tp(self.device, f"Master unlink S")
            self.shm_s.unlink()
            log_tp(self.device, f"Master unlink LL")
            self.shm_ll.unlink()
            if self.shm_d is not None:
                log_tp(self.device, f"Master unlink D")
                self.shm_d.unlink()


    def fwd_barrier(self):
        if _tp_count:
            self._cnt_fwd_barrier += 1
        if _tp_no_reduce or _tp_no_barrier:
            return
        ext.pg_barrier(self.ptr_g, self.dev_g, self.active_devices, self.device, self.abort_flag)


    def broadcast(self, tensor: torch.Tensor, src_device: int):
        # Large broadcasts (a prefill chunk's stream stack from the PLE owner) over the RCCL group: a plain
        # copy, so bit-identical. Every rank sees the same shape and takes the same path
        if self.rccl and tensor.numel() * tensor.element_size() >= _tp_rccl_min:
            t = tensor if tensor.is_contiguous() else tensor.contiguous()
            dist.broadcast(t, src = self.active_devices.index(src_device))
            if t is not tensor:
                tensor.copy_(t)
            return

        if tensor.numel() * tensor.element_size() <= 2048:
            ext.pg_broadcast_ll(
                self.ptr_g,
                self.dev_g,
                self.active_devices,
                self.device,
                src_device,
                tensor,
                self.dev_ll,
                SHBUF_SIZE_LL,
                self.abort_flag
            )
        else:
            ext.pg_broadcast(
                self.ptr_g,
                self.dev_g,
                self.active_devices,
                self.device,
                src_device,
                tensor,
                self.dev_b,
                self.shbuf_size,
                self.abort_flag
            )


    def can_direct_all_reduce(self, tensor: torch.Tensor) -> bool:
        if self.direct_max_wire <= 0:
            return False
        n = tensor.numel()
        if n == 0 or (n & 7) != 0 or n * 2 > self.direct_max_wire:
            return False
        if not tensor.is_contiguous():
            return False
        dt = tensor.dtype
        if dt == torch.half and _no_fp16_wire_env:
            return False
        return dt in (torch.float, torch.half, torch.bfloat16)

    def supports_fused_ar_rmsnorm(self, x: torch.Tensor) -> bool:
        if not _fused_ar_norm_env or self.direct_max_wire <= 0:
            return False
        n = x.numel()
        return (
            n > 0 and n * 2 <= self.direct_max_wire and
            x.is_contiguous() and (x.shape[-1] & 7) == 0 and
            x.dtype in (torch.float, torch.half)
        )

    def arm_defer_all_reduce(self, armed: bool):
        self._defer_collect = armed
        if armed:
            self._deferred_collect = None

    def try_defer_all_reduce(self, tensor: torch.Tensor, contribution: bool) -> bool:
        if self._defer_collect and self.can_direct_all_reduce(tensor):
            self._defer_collect = False
            self._deferred_collect = (tensor, contribution)
            return True
        return False

    def take_deferred_all_reduce(self):
        d = self._deferred_collect
        self._deferred_collect = None
        return d

    # Row-sharded prefill (EXL3_TP_HC_SHARD, see TransformerBlock._forward_rows): each rank keeps rows
    # [r0, r1) of the residual streams, the sublayer inputs are gathered and their outputs reduce-scattered
    # by rows over the RCCL group. Shards are ceil(R / world) rows; the last one may be short, so the
    # collectives run on padded buffers when R is not a multiple of the world size
    row_shard = None

    def rows_shard(self, rows: int) -> tuple | None:
        if not self.rccl:
            return None
        world = len(self.active_devices)
        rank = self.active_devices.index(self.device)
        rs = (rows + world - 1) // world
        r0 = min(rows, rank * rs)
        return r0, min(rows, r0 + rs), rs, rows

    def rows_all_gather(self, local: torch.Tensor, shard: tuple) -> torch.Tensor:
        """local: this rank's rows (r1 - r0, ...) -> all rows (R, ...), a fresh contiguous tensor"""
        r0, r1, rs, rows = shard
        world = len(self.active_devices)
        tail = tuple(local.shape[1:])
        if local.shape[0] != rs or not local.is_contiguous():
            pad = local.new_zeros((rs,) + tail)
            pad[: r1 - r0].copy_(local)
            local = pad
        full = local.new_empty((world * rs,) + tail)
        dist.all_gather_into_tensor(full, local)
        return full[:rows]

    def rows_reduce_scatter(self, tensor: torch.Tensor, shard: tuple, contribution: bool = True):
        """Sum the ranks' partial tensors (R rows, any trailing shape) into this rank's rows [r0, r1) of
        tensor, in place; the other rows keep this rank's partial values"""
        r0, r1, rs, rows = shard
        world = len(self.active_devices)
        t2 = tensor.view(rows, -1)
        if not contribution:
            t2.zero_()
        wire = torch.bfloat16 if t2.dtype == torch.float32 and not _nccl_fp32 else t2.dtype
        if world * rs == rows and wire == t2.dtype and t2.is_contiguous():
            inp = t2
        else:
            inp = torch.zeros((world * rs, t2.shape[1]), dtype = wire, device = t2.device)
            inp[:rows].copy_(t2)
        out = torch.empty((rs, t2.shape[1]), dtype = wire, device = t2.device)
        dist.reduce_scatter_tensor(out, inp)
        t2[r0:r1].copy_(out[: r1 - r0])

    def all_reduce(self, tensor: torch.Tensor, contribution: bool = True):
        if _tp_count:
            self._cnt_all_reduce += 1
        if _tp_no_reduce:
            # Benchmark pass: the local partial stays in the tensor (in-place contract kept)
            return
        if self.can_direct_all_reduce(tensor):
            stage = self.direct_stage
            self.direct_stage = (stage + 1) & 0x7fffffff
            ext.pg_all_reduce_direct(
                self.ptr_g,
                self.dev_g,
                self.world_size,
                self.rank,
                self.device,
                tensor,
                contribution,
                self.dev_d,
                stage,
                self.abort_flag,
            )
            return
        # Every rank reduces a tensor of the same shape and dtype, so all of them take the same path
        if self.rccl and tensor.numel() * tensor.element_size() >= _tp_rccl_min:
            if not contribution:
                tensor.zero_()
            if tensor.dtype == torch.float32 and not _nccl_fp32:
                temp = tensor.to(torch.bfloat16)
                dist.all_reduce(temp)
                tensor.copy_(temp)
            elif not tensor.is_contiguous():
                temp = tensor.contiguous()
                dist.all_reduce(temp)
                tensor.copy_(temp)
            else:
                dist.all_reduce(tensor)
            return
        ext.pg_all_reduce_cpu(
            self.ptr_g,
            self.dev_g,
            self.active_devices,
            self.device,
            self.active_devices[0],
            tensor,
            contribution,
            self.dev_r,
            SHBUF_SIZE_R,
            self.master,
            self.abort_flag
        )

    def all_reduce_resid_rmsnorm(
        self,
        partial_y: torch.Tensor,
        residual_x: torch.Tensor,
        norm,
        contribution: bool = True,
        out_dtype: torch.dtype = torch.half,
    ) -> torch.Tensor:
        y_norm = torch.empty(partial_y.shape, dtype = out_dtype, device = partial_y.device)
        stage = self.direct_stage
        self.direct_stage = (stage + 1) & 0x7fffffff
        ext.pg_all_reduce_direct_resid_rmsnorm(
            self.ptr_g,
            self.dev_g,
            self.world_size,
            self.rank,
            self.device,
            partial_y,
            residual_x,
            norm.weight,
            y_norm,
            norm.rms_norm_eps,
            norm.constant_bias,
            norm.constant_scale,
            contribution,
            self.dev_d,
            stage,
            self.abort_flag,
        )
        return y_norm


    def gather(
        self,
        tensor: torch.Tensor,
        out_tensor: torch.Tensor | None,
        gather_devices: torch.Tensor | None,
        out_device: int,
        ldims: list[int]
    ):
        if out_device == self.device:
            assert out_tensor is not None, \
                f"Gather: Output device must supply output tensor"
            assert out_tensor.shape[-1] == sum(ldims), \
                f"Gather: Output tensor must match size of concatenated slices: {sum(ldims)}"

        ext.pg_gather(
            self.ptr_g,
            self.dev_g,
            gather_devices,
            self.device,
            out_device,
            tensor,
            out_tensor,
            ldims,
            self.dev_b,
            self.shbuf_size,
            self.abort_flag
        )


    def gather_small(
        self,
        tensor: torch.Tensor,
        out_tensor: torch.Tensor | None,
        gather_devices: torch.Tensor | None,
        out_device: int,
        ldims: list[int]
    ):
        if out_device == self.device:
            assert out_tensor is not None, \
                f"Gather small: Output device must supply output tensor"
            assert out_tensor.shape[-1] == sum(ldims), \
                f"Gather small: Output tensor must match size of concatenated slices: {sum(ldims)}"

        ext.pg_gather_small(
            self.ptr_g,
            self.dev_g,
            gather_devices,
            self.device,
            out_device,
            tensor,
            out_tensor,
            ldims,
            self.dev_s,
            SHBUF_SIZE_S,
            self.abort_flag
        )


    def run_cpu_reduce_jobs(self):
        # if not self.cpu_is_pinned:
        #     set_process_priority_and_affinity()
        #     self.cpu_is_pinned = True
        ext.run_cpu_reduce_jobs(
            self.ptr_g,
            self.ptr_r,
            SHBUF_SIZE_R,
        )


    def end_cpu_reduce_jobs(self):
        if _tp_count:
            # One tick per dispatched forward pass on this rank (mp_model_forward calls this
            # exactly once per pass, draft passes included)
            self._cnt_steps += 1
            if self._cnt_steps >= _tp_count_window:
                log_tp(self.device, f"TP-COUNT window ({self._cnt_steps} passes): "
                                    f"all_reduce {self._cnt_all_reduce}, fwd_barrier {self._cnt_fwd_barrier} "
                                    f"(counters reset)")
                self._cnt_all_reduce = 0
                self._cnt_fwd_barrier = 0
                self._cnt_steps = 0
        if self.master:
            ext.end_cpu_reduce_jobs(
                self.ptr_g,
            )
