import ctypes
import multiprocessing as mp
import threading
import time
from concurrent.futures._base import PENDING
from dataclasses import dataclass, field
from queue import PriorityQueue
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from hivemind.utils.mpfuture import ALL_STATES, MPFuture

from bloombee.utils.hivemind_compat import get_logger

logger = get_logger(__name__)


@dataclass(order=True, frozen=True)
class Task:
    priority: float
    time_submitted: float
    future: MPFuture = field(compare=False)
    args: Sequence[torch.Tensor] = field(compare=False)

    @property
    def uid(self) -> int:
        return self.future._uid


class PrioritizedTaskPool(threading.Thread):
    """
    Aggregates requests from multiple ConnectionHandler instances, orders them for processing in Runtime, then
    returns results (or exception) to the corresponding ConnectionHandler. Runs a background process.
    A single PrioritizedTaskPool services a specific function (e.g. layer1.forward, layer2.forward or layer1.backward)

    :note: unlike hivemind.moe TaskPool, this pool does *not* combine incoming requests into batches.
      This would require grouping requests of different length.

    :param process_func: function to be applied to every formed batch; called by Runtime
        Note that process_func should accept only positional args (Tensors) and return a flat tuple of Tensors
    :param max_batch_size: process at most this many inputs in a batch (task contains have one or several inputs)
         Measured in the total number of tokens (i.e. batch size * sequence length)

    :param name: pool name, used for logging
    :param min_batch_size: process at least this many inputs in a batch, otherwise wait for more
    :param device: if specified, input tensors will be moved to that device by default
    :param start: if True, start automatically at the end of __init__
    """

    def __init__(
        self,
        process_func: callable,
        max_batch_size: int,
        name: str,
        min_batch_size=1,
        device: Optional[torch.device] = None,
        track_transfer_timing: bool = False,
        daemon=True,
        start=False,
    ):
        super().__init__(daemon=daemon, name=name)
        self.process_func = process_func
        # the lower the priority is, the more urgent it is to process this pool
        self._priority = mp.Value(ctypes.c_double, 1.0)

        self.min_batch_size, self.max_batch_size = min_batch_size, max_batch_size
        self.device = device
        self.track_transfer_timing = track_transfer_timing

        self.submitted_tasks = mp.SimpleQueue()  # interaction with ConnectionHandlers
        self._ordered_tasks = PriorityQueue()  # interaction with Runtime - only valid inside Runtime

        self._dispatched_tasks = {}
        self._runtime_transfer_timings: Dict[int, Dict[str, float]] = {}
        self.batch_receiver, self.batch_sender = mp.Pipe(duplex=False)
        self._oldest_undispatched_timestamp = mp.Value(ctypes.c_double, 1.0)
        self.priority = float("inf"), float("inf")  # (first task priority, first task timestamp)

        if start:
            self.start()

    def run(self):
        """Read tasks from incoming queue and put them into a local priority queue"""
        while True:
            task = self.submitted_tasks.get()
            if task is None:
                logger.debug("Shutting down prioritizer thread")
                break

            self._ordered_tasks.put(task, block=True) # _ordered_tasks is a PriorityQueue

    def terminate(self):
        """An alias for hivemind.Runtime that assumes that each TaskPool is a process"""
        self.shutdown()

    def shutdown(self):
        self.submitted_tasks.put(None)  # Shuts down self.run()

    def submit_task(self, *args: Any, priority: float = 0.0) -> MPFuture:
        """ Add task to this pool's queue, return Future for its output.
            Mainly used for managing task submission, ensuring tasks meet size constraints before processing,
            and maintaining task priority. Through MPFuture objects, callers can get results or handle exceptions
            when tasks complete.
        """
        future = MPFuture()
        # Remove shared memory from MPFuture. This disables the .cancel() feature but
        # saves the server from "could not unlink the shared memory file" crashes during rebalancing
        future._shared_state_code = torch.tensor([ALL_STATES.index(PENDING)], dtype=torch.uint8)

        task = Task(priority, time.monotonic(), future, args)  # Create a task object containing priority, submission time, future object and task arguments 
        if self.get_task_size(task) > self.max_batch_size:  # Check if task size exceeds max batch size  
            exc = ValueError(f"Task size greater than max_batch_size ({self.max_batch_size}), it can't be processed")  # If exceeded, raise exception
            task.future.set_exception(exc)  # Set exception to future object  
        else:
            self.submitted_tasks.put(task)  # Add task to submitted task queue, submitted_tasks is a SimpleQueue
            self.batch_sender.send(None)  # use this pipe to count the number of unfinished batches  
            if (task.priority, task.time_submitted) < self.priority:  # Check new task priority and submission time
                self.priority = (task.priority, task.time_submitted)  # Update current priority
        return task.future  # Return task future object

    def get_task_size(self, task: Task) -> int:
        """compute task processing complexity; defaults to the total number of tokens"""
        if task.args and task.args[0].ndim >= 2:
            return task.args[0].shape[0] * task.args[0].shape[1]
        return 1

    def load_batch_to_runtime(
        self, timeout: Optional[float] = None, device: Optional[torch.device] = None
    ) -> Tuple[Any, List[torch.Tensor]]:
        """receive next batch of arrays"""
        # Resolve the target device; both the runtime arg and self.device may be
        # None (CPU-only runtime). torch.device(None) raises TypeError, which
        # previously killed the Runtime thread and left every submitted
        # MPFuture waiting forever (test_priority_pools hung on exactly this).
        target_device = device if device is not None else self.device
        device = torch.device(target_device) if target_device is not None else None
        # print('-=-==-=-=-=-=- task pool: load_batch_to_runtime(): device ', device)
        task = self._ordered_tasks.get(block=True, timeout=timeout)  # Get next task from ordered task queue, may block until timeout 
        batch_inputs = []
        runtime_timing = {
            "t_cpu2gpu_ms": 0.0,
            "t_gpu2gpu_ms": 0.0,
            "input_bytes": 0.0,
            "gpu2gpu_bytes": 0.0,
        }
        for arg in task.args:
            if isinstance(arg, torch.Tensor):
                src_device = arg.device
                tensor_bytes = float(arg.numel() * arg.element_size())
                transfer_start = time.perf_counter()
                moved_arg = (
                    _move_to_device_if_tensor(arg, device, share_memory=False) if device is not None else arg
                )
                transfer_ms = (time.perf_counter() - transfer_start) * 1000.0
                dst_device = moved_arg.device
                if src_device != dst_device:
                    if src_device.type == "cpu" and dst_device.type in ("cuda", "mps"):
                        runtime_timing["t_cpu2gpu_ms"] += transfer_ms
                        runtime_timing["input_bytes"] += tensor_bytes
                    elif src_device.type == "cuda" and dst_device.type == "cuda":
                        runtime_timing["t_gpu2gpu_ms"] += transfer_ms
                        runtime_timing["gpu2gpu_bytes"] += tensor_bytes
                batch_inputs.append(moved_arg)
            else:
                batch_inputs.append(arg)
        if self.track_transfer_timing:
            self._runtime_transfer_timings[task.uid] = runtime_timing
        self._dispatched_tasks[task.uid] = task  # Mark task as dispatched 
        self.batch_receiver.recv()  # reduce the number of active batches
        if not self._ordered_tasks.empty():  # If there are remaining tasks  
            first_remaining_task: Task = self._ordered_tasks.queue[0]  # Get first remaining task in queue
            self.priority = (first_remaining_task.priority, first_remaining_task.time_submitted)  # Update current priority
        return task.uid, batch_inputs  # Return task unique identifier and batch inputs  

    def send_outputs_from_runtime(self, uid: int, batch_outputs: List[torch.Tensor]):
        """send results for a processed batch, previously loaded through load_batch_to_runtime"""
        batch_outputs = list(batch_outputs)
        transfer_start = time.perf_counter()
        batch_outputs = [_move_to_device_if_tensor(output, device="cpu", share_memory=True) for output in batch_outputs]
        if self.track_transfer_timing:
            runtime_timing = self._runtime_transfer_timings.pop(uid, {})
            runtime_timing.update(
                t_gpu2cpu_ms=(time.perf_counter() - transfer_start) * 1000.0,
                output_bytes=float(_estimate_tensor_bytes(batch_outputs)),
                runtime_transfer_valid=1,
            )
            if batch_outputs and isinstance(batch_outputs[-1], dict):
                merged_timing = dict(batch_outputs[-1])
                merged_timing.update(runtime_timing)
                batch_outputs[-1] = merged_timing
            else:
                batch_outputs.append(runtime_timing)
        task = self._dispatched_tasks.pop(uid, None)
        if task is None:
            logger.error(
                f"Internal error: task task with index {uid} is missing from the dictionary; " f"Could not set result"
            )
        else:
            task.future.set_result(batch_outputs)

    def send_exception_from_runtime(self, uid: int, exception: BaseException):
        self._runtime_transfer_timings.pop(uid, None)
        task = self._dispatched_tasks.pop(uid, None)
        if task is None:
            logger.error(
                f"Internal error: task task with index {uid} is missing from the dictionary; "
                f"Could not set exception {exception}"
            )
        else:
            task.future.set_exception(exception)

    @property
    def empty(self):
        return not self.batch_receiver.poll()

    @property
    def priority(self) -> Tuple[float, float]:
        """The priority of this pool equals the (priority, timestamp) of the most important task in it."""
        return float(self._priority.value), float(self._oldest_undispatched_timestamp.value)

    @priority.setter
    def priority(self, item: Tuple[float, float]):
        assert len(item) == 2
        self._priority.value = float(item[0])
        self._oldest_undispatched_timestamp.value = float(item[1])


def _move_to_device_if_tensor(arg: Any, device: Union[torch.device, str], share_memory: bool = False):
    if isinstance(arg, torch.Tensor):
        arg = arg.detach().to(device, non_blocking=not share_memory).requires_grad_(arg.requires_grad)
        # note: it is important that non_blocking is disabled if share_memory=True; using share_memory on a tensor
        # produced by a non-blocking copy will result in undefined behavior (depending on your gpu speed)
        if share_memory:
            arg = arg.share_memory_()
    return arg


def _estimate_tensor_bytes(values: Sequence[Any]) -> int:
    total = 0
    for value in values:
        if isinstance(value, torch.Tensor):
            total += value.numel() * value.element_size()
    return total
