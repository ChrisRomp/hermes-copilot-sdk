"""Turn event projection: only live requests can create Hermes tool calls."""
from collections.abc import Callable
from dataclasses import dataclass
import logging
from uuid import uuid4

from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage

from .errors import CopilotError, handback_failed, map_error
from .notices import FusionNotices
from .output import Output
from .reconcile import arguments, identifier
from .redact import redact
from .usage import Meter

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Pending:
    request_id: str
    call_id: str
    hermes_id: str
    name: str
    arguments: str
    generation: int

    def function_call(self):
        return {"id": self.hermes_id, "type": "function",
                "function": {"name": self.name, "arguments": self.arguments}}


def shape(row):
    """A tool-request row's ``(name, canonical arguments)``."""
    try:
        args = arguments(row.get("arguments"))
    except CopilotError:
        # Never a handed-back request's (those were validated); only the
        # same raw declaration matches it again.
        args = ("unparsed", repr(row.get("arguments")))
    return row.get("name"), args


class AssistantMessage(ChatCompletionMessage):
    reasoning_content: str | None = None


class Turn:
    def __init__(self, names=(), generation=0, *, seen_requests=None, billed=None, awaiting_route=False,
                 auto_resolved=False, display_names=None, after_tools=False):
        self.names = frozenset(names)
        # A continuation over imported tool results (Hermes's nudged retry, a
        # rebuild after a pause): its turn is already past a tool round.
        self.after_tools = after_tools
        # The last round ended with Fusion's documented no-answer stop.
        self.no_answer = False
        self.generation = generation
        self.error = None
        self.output = Output(awaiting_route, auto_resolved=auto_resolved)
        self.emit: Callable[[str, str], None] = lambda *_: None
        self.emit_status: Callable[[str], None] = lambda _: None
        self.notices = (FusionNotices(display_names or {}, lambda row: self.emit_status(row))
                        if (awaiting_route or auto_resolved) else None)
        self.ledger = {}
        # Calls the runtime denied or ran itself in an earlier round of this
        # turn, as (ID, name, arguments): a replay of one is not a new call.
        self.settled = set()
        # Every (name, arguments) each tool-call ID was declared with this
        # turn. An ID declared as two different calls is contradictory, and
        # the turn fails closed rather than end in an empty stop (finish).
        self.declared = {}
        self.conflicted = set()
        self.declarations = {}
        self.failed = set()
        self.native = set()
        self.seen_requests = seen_requests if seen_requests is not None else set()
        self.billed = billed if billed is not None else set()
        self.begin_round()

    def begin_round(self):
        self.settled.update(self.identity(cid) for cid in self.failed | self.native
                            if cid in self.declarations and cid not in self.conflicted)
        self.meter = Meter()
        self.declarations = {}
        self.live = {}
        self.failed = set()
        self.native = set()
        self.output.begin_round()

    def observe(self, event):
        kind, data = event.get("type"), event.get("data") or {}
        call_id = data.get("toolCallId")
        notices = self.notices if event.get('agentId') is None else None
        # Put the route row ahead of any deltas that resolution unblocks.
        # A failed route must pass the output projector's policy check first.
        if notices is not None and kind != 'session.fusion_route_failed':
            notices.observe(kind, data)
        self.output.observe(event, self.emit)
        if notices is not None and kind == 'session.fusion_route_failed':
            notices.observe(kind, data)
        if kind == "assistant.usage":
            acct = data.get("accounting") or {}
            if (acct.get("sourceSessionId"), acct.get("usageId")) not in self.billed:
                self.meter.observe(data)
        elif kind == "session.error" and not event.get("agentId"):
            self.error = data
        elif kind == "session.idle" and not event.get("agentId") and data.get("aborted"):
            raise CopilotError("Copilot SDK turn was aborted", 400, "copilot_aborted", terminal=True)
        elif kind == "assistant.message" and not event.get("agentId"):
            fusion = data.get("fusion") or {}
            if not fusion.get("commitId") and fusion.get("conversationScope") != "review":
                for request in data.get("toolRequests") or ():
                    cid = identifier(request.get("toolCallId"))
                    self.declarations.setdefault(cid, data)
                    if self.declared.setdefault(cid, shape(request)) != shape(request):
                        self.conflicted.add(cid)
        elif kind == "tool.execution_complete" and call_id not in self.live:
            # No external request: a failed Hermes call, or a call the runtime ran
            # itself. Either way it is settled and never becomes a Hermes tool call.
            if data.get("success") is False:
                self.failed.add(call_id)
            else:
                self.native.add(call_id)
            if call_id in self.declarations:
                row = next((r for r in self.declarations[call_id].get("toolRequests") or ()
                            if r.get("toolCallId") == call_id), {})
                if row.get("mcpServerName") or data.get("success") is not False:
                    log.info("Copilot SDK runtime settled tool %s (owner %s) natively; releasing Hermes calls",
                             redact(row.get("mcpToolName") or row.get("name") or "?", 80),
                             redact(row.get("mcpServerName") or "runtime", 80))
        elif kind == "external_tool.requested":
            rid = identifier(data.get("requestId"))
            if rid in self.seen_requests:
                return
            name = identifier(data.get("toolName"))
            if name not in self.names or data.get("hasHandler") is not False:
                raise handback_failed("SDK requested an unregistered or SDK-handled tool")
            cid = identifier(call_id)
            if cid in self.live:
                raise handback_failed("SDK produced ambiguous external tool IDs")
            request = Pending(rid, cid, f"call_{uuid4().hex}", name, arguments(data.get("arguments")), self.generation)
            self.live[cid] = self.ledger[rid] = request
            self.seen_requests.add(rid)

    def batch(self):
        if not self.live or not self.live.keys() <= self.declarations.keys():
            return []
        first = self.declarations[next(iter(self.live))]
        ids = [r["toolCallId"] for r in first["toolRequests"]]
        if len(set(ids)) != len(ids) or not self.live.keys() <= set(ids):
            raise handback_failed("SDK interleaved incompatible tool batches")
        if any(cid not in self.live and cid not in self.failed and cid not in self.native for cid in ids):
            return []
        batch = []
        for row in first["toolRequests"]:
            if request := self.live.get(row["toolCallId"]):
                if request.name != row.get("name") or request.arguments != arguments(row.get("arguments")):
                    raise handback_failed("SDK tool request disagrees with its declaration")
                batch.append(request)
        return batch

    def identity(self, cid):
        """A call declared this round, as ``(ID, name, arguments)``."""
        row = next((r for r in self.declarations[cid].get("toolRequests") or ()
                    if identifier(r.get("toolCallId")) == cid), {})
        return cid, *shape(row)

    def unresolved(self):
        """Tool calls declared this round that are neither live, handed back
        to Hermes this turn, nor completed or denied by the runtime. A
        declaration replays an earlier call only if its ID, name and
        arguments all match: a reused ID with another declaration is a new call."""
        handed_back = {(request.call_id, request.name, request.arguments) for request in self.ledger.values()}
        return [cid for cid in self.declarations
                if cid not in self.live and cid not in self.failed and cid not in self.native
                and (identity := self.identity(cid)) not in handed_back and identity not in self.settled]

    def finish(self, model, *, idle):
        if self.error is not None:
            raise map_error(event=self.error)
        batch = self.batch()
        if self.live and (not batch or idle):
            raise handback_failed("SDK did not resolve its live tool batch")
        tool_text = (Output.answer_text(self.declarations[batch[0].call_id]) or None) if batch else None
        content, reasoning = self.output.answer(tool_text, has_tools=bool(batch), emit=self.emit)
        # The documented Fusion no-answer ending: an empty stop message, the
        # only one whose round the registry keeps for a retry (_settled_round).
        # A routing turn past a tool round ends this way even when it goes
        # straight to idle with no message at all (no content to discard).
        self.no_answer = not batch and self.output.mode in {'staged', 'routing'} and (
            content == '' or content is None and bool(self.ledger or self.after_tools))
        if self.no_answer and content is None:
            content, reasoning = self.output.no_answer('routing went idle after tools with no output')
        if not batch and not content:
            if not (self.no_answer or self.ledger or self.after_tools):
                raise CopilotError("Copilot SDK went idle without a final assistant response", 503, "empty_response")
            if self.conflicted:
                # One ID declared as different calls: whichever the bookkeeping
                # kept, an empty stop could drop the other.
                raise handback_failed("SDK declared one tool call ID as different calls")
            if self.unresolved():
                # A call declared this round that was never handed back nor
                # settled by the runtime: an empty stop would silently drop it.
                raise handback_failed("SDK did not resolve its declared tool calls")
            if not self.no_answer:
                # A model may end a tool round with no text (a reaction can be
                # the reply): an empty stop, for Hermes's own empty-response handling.
                log.info("Copilot SDK: the turn settled with no text after a tool round; returning an empty stop")
            content = ''
        message = AssistantMessage(role="assistant", content=content, reasoning_content=reasoning,
                                        tool_calls=[r.function_call() for r in batch] if batch else None)
        usage = self.meter.finish(root_tokens=self.output.root_tokens, pattern=self.output.pattern,
                                  staged=self.output.mode == "staged", model_uses=self.output.notices)
        self.billed.update(self.meter.calls)
        return ChatCompletion(id=f"chatcmpl-{uuid4().hex}", model=model, created=0, object="chat.completion",
                              choices=[Choice(index=0, finish_reason="tool_calls" if batch else "stop", message=message)],
                              usage=usage), batch
