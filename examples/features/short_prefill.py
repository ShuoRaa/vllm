# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental async scheduler for bursts of short and long text prompts.

Add examples/features to PYTHONPATH and pass
--scheduler-cls short_prefill.ShortPrefillScheduler to vllm serve.
This trades long-prompt latency for earlier first tokens on short prompts.
"""

import time
from itertools import islice

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import RequestQueue, SchedulingPolicy
from vllm.v1.request import RequestStatus

WINDOW = 64
SHORT_TOKENS = 512
MAX_BYPASS_SECONDS = 1.0


def prioritize_short_prompts(waiting: RequestQueue, now: float) -> None:
    """Stably partition only the fresh, unstarted prefix of the FCFS queue."""
    short = []
    long = []
    needs_reorder = False
    for request in islice(waiting, WINDOW):
        if (
            request.status != RequestStatus.WAITING
            or request.num_computed_tokens
            or now - request.arrival_time > MAX_BYPASS_SECONDS
        ):
            break
        if request.num_prompt_tokens <= SHORT_TOKENS:
            short.append(request)
            if long:
                needs_reorder = True
        else:
            long.append(request)

    if not needs_reorder:
        return
    for _ in range(len(short) + len(long)):
        waiting.pop_request()
    waiting.prepend_requests(reversed(long))
    waiting.prepend_requests(reversed(short))


class ShortPrefillScheduler(AsyncScheduler):
    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if (
            not throttle_prefills
            and self.policy == SchedulingPolicy.FCFS
            and not self.cache_aware_window
            and len(self.waiting) > 1
            and len(self.running) < self.max_num_active_reqs
        ):
            prioritize_short_prompts(self.waiting, time.time())
        return super().schedule(throttle_prefills)
