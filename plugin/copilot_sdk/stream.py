"""Bridge one runtime attempt to Hermes's synchronous OpenAI stream consumer."""
from queue import Empty, SimpleQueue
from threading import Event
from time import monotonic
from types import SimpleNamespace as NS
from uuid import uuid4


_DONE = object()
_STATUS = object()
_KEEPALIVE = object()
# Most frequent empty keepalive chunk while the runtime makes progress without
# visible output (staged Fusion phases, sub-agents): far below Hermes's stale
# timeout, and rare enough not to flood its consumer.
_KEEPALIVE_EVERY = 5.0


class Stream:
    def __init__(self, client, options):
        self.client = client
        self.id = f'chatcmpl-{uuid4().hex}'
        self.events = SimpleQueue()
        self.closed = Event()
        self.tail = None
        self._kept = monotonic()
        self.ticket = client._submit(options, emit=self.emit, emit_status=self.emit_status,
                                     keepalive=self.keepalive)
        self.ticket.future.add_done_callback(lambda _: self.events.put(_DONE))

    def emit(self, field, text):
        if not self.closed.is_set():
            if field is not _STATUS:
                self._kept = monotonic()
            self.events.put((field, text))

    def emit_status(self, text):
        self.emit(_STATUS, text)

    def keepalive(self):
        """Runtime progress with nothing to show: keep Hermes's stale-stream timer fed."""
        now = monotonic()
        if not self.closed.is_set() and now - self._kept >= _KEEPALIVE_EVERY:
            self._kept = now
            self.events.put(_KEEPALIVE)

    def __iter__(self):
        return self

    def _chunk(self, *, delta=None, finish_reason=None, usage=None):
        return NS(id=self.id, model=self.ticket.model, object='chat.completion.chunk', created=0,
                  choices=[] if usage is not None else [NS(index=0, delta=NS(**(delta or {})),
                                                           finish_reason=finish_reason)], usage=usage)

    def __next__(self):
        if self.closed.is_set() or self.ticket.cancelled.is_set():
            raise StopIteration
        try:
            if self.tail is not None:
                return next(self.tail)
            while True:
                # The ticket's window moves with runtime progress (docs/DESIGN.md#progress-and-timeouts).
                remaining = self.ticket.remaining()
                if remaining <= 0:
                    raise self.ticket.timed_out()
                try:
                    item = self.events.get(timeout=remaining)
                except Empty:
                    continue  # progress may have moved the window; re-check
                if self.closed.is_set() or self.ticket.cancelled.is_set():
                    raise StopIteration
                if item is _DONE:
                    self.tail = self._finish(self.ticket.future.result())
                    return next(self.tail)
                if item is _KEEPALIVE:
                    return self._chunk()  # empty delta: no text, reasoning or tool calls
                field, text = item
                if field is _STATUS:
                    self.ticket.publish_status(text)
                else:
                    return self._chunk(delta={field: text})
        except StopIteration:
            raise
        except Exception as exc:
            self.close()
            raise self.client._failed(self.ticket, exc) from None

    def _finish(self, response):
        choice = response.choices[0]
        if choice.message.tool_calls:
            calls = [NS(index=i, id=call.id, type='function', function=call.function)
                     for i, call in enumerate(choice.message.tool_calls)]
            yield self._chunk(delta={'role': 'assistant', 'tool_calls': calls})
        yield self._chunk(finish_reason=choice.finish_reason)
        self.client._settle(self.ticket, response)
        self.closed.set()  # Normal cleanup must preserve a paused tool batch.
        yield self._chunk(usage=response.usage)

    def close(self):
        if not self.closed.is_set():
            self.closed.set()
            self.client._cancel_ticket(self.ticket, active_only=True)
            self.client._settle(self.ticket)
            self.events.put(_DONE)
