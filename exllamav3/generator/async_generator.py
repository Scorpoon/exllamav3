from __future__ import annotations
from collections import deque
from .generator import Generator
from .job import Job
import asyncio
import os
import threading
import torch

# EXL3_ASYNC_THREAD=1: run synchronous Generator work on a dedicated single-thread executor
_ASYNC_THREAD = os.environ.get("EXL3_ASYNC_THREAD", "0") != "0"

# Sentinel pushed to an AsyncJob's queue on cancellation so a consumer parked in queue.get() wakes up and
# exits, rather than waiting forever for results that will no longer be produced
_CANCELLED_SENTINEL = object()

# Event loop passes after a generator step that streamed nothing, i.e. prompt ingestion (see _run_iteration)
PREFILL_YIELDS = 8

class AsyncGenerator:
    """
    Async wrapper for dynamic generator. See definition of Generator.
    """
    def __init__(self, *args, **kwargs):
        self.generator = Generator(*args, **kwargs)
        self.jobs = {}
        self.error = None
        self._closed = False
        self.condition = asyncio.Condition()
        # Short-lived lock protecting pending enqueues/mutations handed off to the worker thread;
        # never held across Generator.iterate() so the event loop stays responsive
        self._op_lock = threading.Lock()
        self._pending_enqueues = deque()
        self._pending_muts = deque()
        self.executor = None
        if _ASYNC_THREAD:
            from concurrent.futures import ThreadPoolExecutor
            dev = torch.cuda.current_device() if torch.cuda.is_available() else None
            def _init_thread():
                if dev is not None:
                    torch.cuda.set_device(dev)
                from ..util.host_sampler import start as _host_sample
                _host_sample("generator thread")
            self.executor = ThreadPoolExecutor(max_workers = 1, thread_name_prefix = "exl3_iterate",
                                               initializer = _init_thread)
        self.iteration_task = asyncio.create_task(self._run_iteration())

    async def _run_iteration(self):
        try:
            while True:
                # Sleep while there is no async work registered. The condition releases its lock while waiting and
                # is notified by enqueue() or close(), so this background task does not spin between requests.
                async with self.condition:
                    # Wake when the first job arrives or when close() has cancelled the iteration task.
                    # While idle, continue the disk flush in steps (Generator.idle_work). Each step is short, so a
                    # new job waits for at most one step
                    while not (len(self.jobs) > 0 or self.iteration_task.cancelled()):
                        if self.executor is not None:
                            idle = await asyncio.get_running_loop().run_in_executor(
                                self.executor, self.generator.has_idle_work
                            )
                        else:
                            idle = self.generator.has_idle_work()
                        if self.jobs or self.iteration_task.cancelled():
                            break
                        if idle:
                            try:
                                await asyncio.wait_for(self.condition.wait(), timeout = 0.25)
                            except asyncio.TimeoutError:
                                pass
                            if not self.jobs:
                                if self.executor is not None:
                                    await asyncio.get_running_loop().run_in_executor(
                                        self.executor, self.generator.idle_work
                                    )
                                else:
                                    self.generator.idle_work()
                        else:
                            await self.condition.wait()

                # Drive exactly one synchronous generator step and fan out any returned events to the owning
                # AsyncJob queues. Missing jobs can happen if a job was cancelled after iterate() started.
                # Delivery must never block: this single task serves every job, so waiting on one stalled
                # consumer (e.g. a disconnected client that stopped draining its queue) would wedge the whole
                # generator (issue #227).
                if self.executor is not None:
                    results = await asyncio.get_running_loop().run_in_executor(self.executor, self._iterate_step)
                else:
                    results = self.generator.iterate()
                self.deliver_results(results)

                # Yield back to the event loop so result consumers and cancellation requests can run between
                # generator iterations, even if the synchronous generator immediately has more work available.
                # A closed connection takes several passes to end up cancelling its job, and a prefill chunk can
                # take seconds at a long context: with one pass per chunk, the job would read several more of them.
                streaming = any(result.get("stage") == "streaming" for result in results)
                for _ in range(1 if streaming else PREFILL_YIELDS):
                    await asyncio.sleep(0)

        except asyncio.CancelledError:
            # Silently return on cancel
            return

        except Exception as e:
            # If the generator throws an exception it won't pertain to any one ongoing job, so push it to all of
            # them. The iteration task ends here and the generator is unusable, so record the error and deliver
            # it to any job enqueued later as well, instead of letting those jobs wait forever on a dead loop.
            self.error = e
            # The cache contents are not known to be correct now: the disk tier must not keep them
            disk = getattr(self.generator, "disk_page_cache", None)
            if disk is not None:
                if self.executor is not None:
                    await asyncio.get_running_loop().run_in_executor(self.executor, disk.abort)
                else:
                    disk.abort()
            for async_job in self.jobs.values():
                async_job.put_result(e)
            self.jobs.clear()

    def _drain_ops(self) -> list:
        failed = []
        with self._op_lock:
            enqueues = list(self._pending_enqueues)
            self._pending_enqueues.clear()
            muts = list(self._pending_muts)
            self._pending_muts.clear()
        for j in enqueues:
            self.generator.pending_jobs.append(j)
            if self.generator.disk_page_cache is not None:
                for seq in j.sequences:
                    hashes = seq.page_hashes if seq.max_cached_pages is None else seq.page_hashes[:seq.max_cached_pages]
                    self.generator.disk_page_cache.prefetch(hashes, self.generator.pagetable.access_serial)
        for j, fn, args in muts:
            if j not in self.generator.active_jobs and j not in self.generator.pending_jobs:
                continue
            try:
                fn(*args)
            except Exception as e:
                try:
                    self.generator.cancel(j)
                except Exception:
                    pass
                failed.append({"job": j, "stage": "error", "error": e})
        return failed

    def _iterate_step(self):
        failed = self._drain_ops()
        if self.generator.num_remaining_jobs() == 0:
            return failed
        results = self.generator.iterate()
        return failed + results if failed else results

    def _enqueue_mut(self, job: Job, fn, args: tuple):
        with self._op_lock:
            self._pending_muts.append((job, fn, args))

    def _has_pending_constrain(self, job: Job) -> bool:
        with self._op_lock:
            return any(j is job and fn == job.constrain_output_now for j, fn, _ in self._pending_muts)

    def deliver_results(self, results):
        """
        Fan generator results out to the owning AsyncJob queues. Missing jobs can happen if a job
        was cancelled after iterate() started. Delivery must never block: this single task serves
        every job, so waiting on one stalled consumer would wedge the whole generator (issue #227).
        """
        for result in results:
            job = result["job"]
            async_job = self.jobs.get(job)
            if not async_job:
                continue
            if result.get("stage") == "error":
                # Per-job failure contained by Generator.reap_failed_job. The raw exception
                # must go into the queue as an exception object, not as a result dict:
                # __aiter__ re-raises queued exceptions, which the server surfaces as an
                # error for this request. A dict here would instead stream as a clean
                # (empty) completion.
                async_job.put_result(result["error"])
                del self.jobs[job]
                continue
            async_job.put_result(result)
            if result["eos"]:
                del self.jobs[job]

    def enqueue(self, job: AsyncJob):
        if self._closed:
            raise RuntimeError("AsyncGenerator is closed")

        # The iteration task died on a generator exception; surface it to the new job's consumer immediately
        if self.error is not None:
            job.put_result(self.error)
            return

        # Track the AsyncJob before enqueueing the underlying Job so any immediate generator result has a queue to
        # land in. The sync generator still owns scheduling and serial assignment.
        assert job.job not in self.jobs
        self.jobs[job.job] = job
        try:
            if self.executor is not None:
                # Prepare and validate synchronously (reads only immutable generator config and
                # job_serial) so callers see enqueue errors immediately without blocking on an
                # in-flight iterate(); the worker thread moves the job into pending_jobs before
                # the next iterate()
                job.job.prepare_for_queue(self.generator, self.generator.job_serial)
                self.generator.job_serial += 1
                with self._op_lock:
                    self._pending_enqueues.append(job.job)
            else:
                self.generator.enqueue(job.job)
        except Exception:
            # A rejected job (e.g. too long for the cache) must not stay tracked: it would never produce a
            # result, and a non-empty job map keeps the iteration loop spinning instead of idling
            del self.jobs[job.job]
            raise

        # Condition.notify_all() must run while holding the condition lock, so schedule a tiny coroutine instead of
        # trying to notify directly from this synchronous method.
        asyncio.create_task(self._notify_condition())

    async def _notify_condition(self):
        async with self.condition:
            self.condition.notify_all()

    async def close(self):
        self._closed = True
        self.iteration_task.cancel()

        # Force a re-check of the condition to unlock the loop
        await self._notify_condition()
        try:
            await self.iteration_task
        except asyncio.CancelledError:
            pass

        # Wake any consumers still parked on job queues; no more results will be produced
        for async_job in self.jobs.values():
            async_job.put_result(_CANCELLED_SENTINEL)
        self.jobs.clear()

        # Release what the sync generator holds on the host (recurrent checkpoints, the CPU page cache
        # tier, pinned buffers) now: the failed jobs and their tracebacks can keep it reachable for a while
        with self._op_lock:
            self._pending_enqueues.clear()
            self._pending_muts.clear()
        ex = self.executor
        if ex is not None:
            self.executor = None
            await asyncio.get_running_loop().run_in_executor(ex, self.generator.close)
            ex.shutdown(wait = True)
        else:
            self.generator.close()

    async def cancel(self, job: AsyncJob):
        # Remove the underlying Job from the synchronous generator first so no new tokens are produced, then drop
        # the async mapping so any late results from an in-flight iteration are ignored. Finally wake the job's
        # consumer in case it is parked in queue.get(), waiting for a result that will never arrive.
        # After a generator exception the sync generator's state is suspect and every job was already delivered
        # the error; don't poke it from consumers' cleanup handlers, or their except/finally blocks can be hit
        # with a second exception.
        # The mapping goes even if the sync generator raises, or the iteration loop would keep spinning on a job
        # that produces nothing
        try:
            if self.error is None:
                ex = self.executor
                if ex is not None:
                    with self._op_lock:
                        if self._pending_muts:
                            self._pending_muts = deque(m for m in self._pending_muts if m[0] is not job.job)
                        was_pending = False
                        if job.job in self._pending_enqueues:
                            self._pending_enqueues.remove(job.job)
                            was_pending = True
                    if not was_pending and not self._closed:
                        await asyncio.get_running_loop().run_in_executor(ex, self.generator.cancel, job.job)
                else:
                    self.generator.cancel(job.job)
        finally:
            if job.job in self.jobs:
                del self.jobs[job.job]
                job.put_result(_CANCELLED_SENTINEL)


class AsyncJob:
    """
    Async wrapper for dynamic generator job. See definition of Job.
    """
    def __init__(self, generator: AsyncGenerator, *args: object, **kwargs: object):
        self.generator = generator
        self.job = Job(*args, **kwargs)
        # The queue is unbounded and written with put_nowait: the shared iteration task must never block on a
        # consumer that stopped draining (see _run_iteration). Growth is paced by the sync generator's own token
        # rate and ends when the job completes or is cancelled, which is the frontend's responsibility on client
        # disconnect.
        self.queue = asyncio.Queue()
        self.generator.enqueue(self)
        self.cancelled = False

    def put_result(self, result):
        self.queue.put_nowait(result)

    async def __aiter__(self):
        while True:
            # cancel() sets this flag after removing the job from the generator; the iterator exits cleanly instead
            # of waiting forever for an EOS event that will no longer be produced.
            if self.cancelled:
                break

            # Results are pushed by AsyncGenerator._run_iteration(). Exceptions are broadcast to all queues if the
            # shared generator loop fails, so consuming code sees the error at the await point. The sentinel wakes
            # this iterator when the job is cancelled from another task while parked here.
            result = await self.queue.get()
            if result is _CANCELLED_SENTINEL:
                break
            if isinstance(result, Exception):
                raise result
            yield result
            if result["eos"]:
                break

    def constrain_output_now(self, output: str | torch.Tensor):
        """
        Inject a fixed token string into the job's output stream; see Job.constrain_output_now. Safe to
        call from any coroutine on the generator's event loop. Note that tokens already sampled by the
        shared iteration task but still queued for this consumer precede the injection in the stream.
        """
        if self.generator.executor is not None:
            assert self.job.generator is not None, \
                "Job must be enqueued before constraining output"
            if isinstance(output, torch.Tensor):
                assert output.dim() == 2 and output.shape[0] == 1, \
                    "Forced token IDs must be a (1, S) tensor"
                assert output.shape[-1] > 0, "Cannot constrain output to an empty token sequence"
            self.generator._enqueue_mut(self.job, self.job.constrain_output_now, (output,))
        else:
            self.job.constrain_output_now(output)

    def set_sampler(self, sampler):
        """
        Replace the sampler mid-generation; see Job.set_sampler. Safe to call from any coroutine on the
        generator's event loop, including the body of an `async for` over this job. Results already queued
        for this consumer were sampled before the change.
        """
        if self.generator.executor is not None:
            self.generator._enqueue_mut(self.job, self.job.set_sampler, (sampler,))
        else:
            self.job.set_sampler(sampler)

    def set_filters(self, filters):
        """
        Replace the filters mid-generation; see Job.set_filters and set_sampler above.
        """
        if self.generator.executor is not None:
            if self.job.forced_ids is not None or self.generator._has_pending_constrain(self.job):
                raise ValueError("Cannot replace filters while a constrain_output_now() injection is still pending")
            self.generator._enqueue_mut(self.job, self.job.set_filters, (filters,))
        else:
            self.job.set_filters(filters)

    def set_banned_strings(self, banned_strings):
        """
        Replace the banned strings mid-generation; see Job.set_banned_strings and set_sampler above.
        """
        if self.generator.executor is not None:
            if self.job.generator is not None:
                self.job._check_banned_strings([s.lower() for s in banned_strings or []])
            self.generator._enqueue_mut(self.job, self.job.set_banned_strings, (banned_strings,))
        else:
            self.job.set_banned_strings(banned_strings)

    async def cancel(self):
        # Delegate cancellation to the wrapper so it can update both the sync generator queue and the async job map,
        # then mark this iterator as closed for any current or future consumers.
        await self.generator.cancel(self)
        self.cancelled = True
