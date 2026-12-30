"""Count actual serialized application bytes, including codec metadata.
No networking or access isolation is provided. All algorithm messages must use send().
"""
import io
import json
import hashlib
from pathlib import Path
import torch

class BudgetExceeded(RuntimeError):
    pass

class TorchMessageCodec:
    """Reference codec. Replace BOTH encode/decode for compression experiments.

    torch.save framing, tensor names, shapes, dtypes, and auxiliary state all count.
    Checkpoints on disk are not communication messages.
    """
    def encode(self, message: dict) -> bytes:
        buffer = io.BytesIO()
        torch.save(message, buffer)
        return buffer.getvalue()

    def decode(self, payload: bytes) -> dict:
        return torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)

class MessageSizeMeter:
    def __init__(self, budget_bytes: int, log_path: Path | None = None):
        if not isinstance(budget_bytes, int) or budget_bytes < 0:
            raise ValueError('budget_bytes must be a nonnegative integer')
        self.budget_bytes = budget_bytes
        self.total_bytes = 0
        self.by_direction = {'upload': 0, 'download': 0}
        self.by_client = {}
        self.message_count = 0
        self.rejected_messages = 0
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text('')

    @property
    def remaining_bytes(self):
        return self.budget_bytes - self.total_bytes

    def can_afford(self, nbytes: int):
        if not isinstance(nbytes, int) or nbytes < 0:
            raise ValueError('nbytes must be a nonnegative integer')
        return nbytes <= self.remaining_bytes

    def send(self, payload: bytes, *, direction: str, client_id: int, round_id: int) -> bytes:
        """Call once per recipient. Returns the bytes that the receiver decodes.

        An over-budget message is rejected before accounting changes; successful
        messages are never rolled back, even if a later operation fails.
        """
        if direction not in self.by_direction:
            raise ValueError('direction must be upload or download')
        if not isinstance(payload, bytes):
            raise TypeError('Serialize first: payload must be bytes')
        if not self.can_afford(len(payload)):
            self.rejected_messages += 1
            raise BudgetExceeded(f'{len(payload)} bytes requested; {self.remaining_bytes} remain')
        self.total_bytes += len(payload)
        self.by_direction[direction] += len(payload)
        key = str(client_id)
        self.by_client[key] = self.by_client.get(key, 0) + len(payload)
        self.message_count += 1
        event = {'message_id': self.message_count, 'round': round_id,
                 'client_id': int(client_id), 'direction': direction,
                 'bytes': len(payload), 'cumulative_bytes': self.total_bytes,
                 'sha256': hashlib.sha256(payload).hexdigest()}
        if self.log_path:
            with self.log_path.open('a') as f:
                f.write(json.dumps(event) + '\n')
        return payload

    def summary(self):
        return {'budget_bytes': self.budget_bytes, 'total_bytes': self.total_bytes,
                'remaining_bytes': self.remaining_bytes,
                'budget_utilization': self.total_bytes / self.budget_bytes if self.budget_bytes else 0.,
                'upload_bytes': self.by_direction['upload'],
                'download_bytes': self.by_direction['download'],
                'message_count': self.message_count, 'rejected_messages': self.rejected_messages,
                'bytes_by_client': dict(self.by_client)}
