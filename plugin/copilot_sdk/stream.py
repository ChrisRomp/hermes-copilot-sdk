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
        if self.ticket.cancelled.is_set():
            raise StopIteration
        if self.tail is not None:
            # The response is settled (_finish); only its terminal chunks remain.
            return next(self.tail)
        if self.closed.is_set():
            raise StopIteration
        try:
            while True:
                # The ticket's window moves with runtime progress (docs/DESIGN.md#progress-and-timeouts).
                # It bounds a wait for the runtime, not delivery: anything that
                # already arrived is delivered even when the consumer paused
                # past the window, so a finished response is never a timeout.
                remaining = self.ticket.remaining()
                try:
                    item = self.events.get(timeout=remaining) if remaining > 0 else self.events.get_nowait()
                except Empty:
                    if remaining > 0:
                        continue  # progress may have moved the window; re-check
                    if not self.ticket.future.done():
                        raise self.ticket.timed_out() from None
                    item = _DONE  # settled; its done callback may not have queued _DONE yet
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
        """Settle the ticket, then return the terminal chunks.

        Settling first records a tool pause before the consumer can see the
        response: a consumer that stops at the ``tool_calls`` or
        ``finish_reason`` chunk and then closes the stream must keep the pause
        (close() is a no-op once ``closed`` is set), or the hand-back would
        rebuild instead of answering the live request.
        """
        self.client._settle(self.ticket, response)
        self.closed.set()
        choice = response.choices[0]
        chunks = []
        if choice.message.tool_calls:
            calls = [NS(index=i, id=call.id, type='function', function=call.function)
                     for i, call in enumerate(choice.message.tool_calls)]
            chunks.append(self._chunk(delta={'role': 'assistant', 'tool_calls': calls}))
        chunks.append(self._chunk(finish_reason=choice.finish_reason))
        chunks.append(self._chunk(usage=response.usage))
        return iter(chunks)

    def close(self):
        self.tail = None  # the consumer is done: drop any undelivered terminal chunks
        if not self.closed.is_set():
            # Closed before the response was known: a real interrupt.
            self.closed.set()
            self.client._cancel_ticket(self.ticket, active_only=True)
            self.client._settle(self.ticket)
            self.events.put(_DONE)
