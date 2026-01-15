from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional
import time

class Status(str, Enum):
    QUEUED_PREFILL = "QUEUED_PREFILL"
    ACTIVE_DECODE = "ACTIVE_DECODE"
    DONE = "DONE"

@dataclass
class KVState:
    prompt_len: int
    seq_len: int
    kv_bytes_est: int

    past_key_values: Any = None
    last_token_id: Optional[int] = None

@dataclass
class Request:
    req_id: str
    prompt: str
    prompt_token_len: int
    max_new_tokens: int

    status: Status = Status.QUEUED_PREFILL

    created_ts: float = field(default_factory=time.time)
    prefill_done_ts: Optional[float] = None
    done_ts: Optional[float] = None

    generated: List[str] = field(default_factory=list)
    kv: Optional[KVState] = None

    def remaining(self) -> int:
        return max(0, self.max_new_tokens - len(self.generated))