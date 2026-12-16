# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental bounded look-ahead for mixed-length text bursts.

Add examples/features to PYTHONPATH and use
--scheduler-cls fair_prefill.FairPrefillScheduler with async scheduling.
"""

import time
from collections.abc import Callable
from itertools import islice

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import RequestQueue, SchedulingPolicy
from vllm.v1.request import Request, RequestStatus


def promote(
    waiting: RequestQueue,
    now: float,
    allowance: int,
    cached: Callable[[Request], int],
) -> str | None:
    """Return the first displaced request ID, if any."""
    cheap: list[Request] = []
    expensive: list[Request] = []
    reordered = False
    for req in islice(waiting, 16):
        if (
            req.status != RequestStatus.WAITING
            or req.num_computed_tokens
            or now - req.arrival_time > 1.0
        ):
            break
        cost = req.num_prompt_tokens
        if cost > 512:
            cost -= cached(req)
        if cost > 512:
            expensive.append(req)
        elif cost > allowance:
            break
        else:
            cheap.append(req)
            allowance -= cost
            if expensive:
                reordered = True
    if not reordered:
        return None
    for _ in range(len(cheap) + len(expensive)):
        waiting.pop_request()
    waiting.prepend_requests(reversed(expensive))
    waiting.prepend_requests(reversed(cheap))
    return expensive[0].request_id


class FairPrefillScheduler(AsyncScheduler):
    _protected: str | None = None

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if self._protected is not None:
            req = self.requests.get(self._protected)
            if req is None or req.status != RequestStatus.WAITING:
                self._protected = None

        if (
            self._protected is None
            and not throttle_prefills
            and self.policy == SchedulingPolicy.FCFS
            and not self.cache_aware_window
            and len(self.waiting) > 1
            and len(self.running) < self.max_num_active_reqs
        ):
            # Bound queue bypass, leaving actual allocation to the scheduler.
            self._protected = promote(
                self.waiting,
                time.time(),
                self.max_num_scheduled_tokens // 2,
                self.kv_cache_manager.get_num_cached_tokens,
            )
        return super().schedule(throttle_prefills)
