"""Project the SDK's root transcript, independent of tier and tool dispatch."""
import logging

from .errors import CopilotError, denied, map_error
from .redact import redact

# The Responses wire's phase vocabulary. Upstream may send any string; only
# these fixed names are ever logged, every other nonempty phase as 'other'.
PHASES = frozenset({'commentary', 'final_answer'})
CANCELLED = {'cancelled', 'canceled', 'aborted', 'interrupted'}

log = logging.getLogger(__name__)


class Output:
    def __init__(self, awaiting_route, *, auto_resolved=False):
        self.mode = 'routing' if awaiting_route else 'direct'
        self.modern_route_started = False
        self.pattern = 'auto' if auto_resolved and not awaiting_route else None
        self.fusion_id = None
        self.scope = None
        self.completion = None
        self.committed = []
        self.committed_ids = {}
        self.phase_failure = None
        self.root_tokens = None
        self.begin_round()

    def begin_round(self):
        self.deferred = []
        self.messages = {}
        self.reasoning = []
        self.text = ''
        self.notices = []

    def notice(self, model, role):
        if model:
            row = {'model': model, 'role': role}
            if row not in self.notices:
                self.notices.append(row)
                log.debug('Copilot SDK using %s (%s)', redact(model, 80), redact(role, 40))

    def resolve(self, mode, emit):
        self.mode = mode
        deferred, self.deferred = self.deferred, []
        for event in deferred:
            self.observe(event, emit)

    def observe(self, event, emit):
        kind, data = event.get('type'), event.get('data') or {}
        fusion = data.get('fusion') or {}
        if event.get('agentId') is not None or data.get('agentId') is not None:
            return
        if kind == 'session.auto_tier_switch_failed':
            raise denied('Copilot could not activate the requested Fusion tier', tier=True)
        if kind == 'session.fusion_route_started':
            self.modern_route_started = True
            self.pattern = None
            self.mode = 'routing'
        elif kind == 'session.fusion_resolved':
            self.fusion_id = data.get('fusionId')
            self.pattern = data.get('pattern')
            plan = data.get('phasePlan') or []
            # Single runs the ordinary root loop and never stages a commit,
            # whatever its plan lists; only another pattern's plan is staged.
            staged = self.pattern in {'cascade', 'critique'} or (bool(plan) and self.pattern != 'single')
            self.resolve('staged' if staged else 'direct' if self.pattern == 'single' else 'routing', emit)
            log.info('Copilot SDK resolved Fusion pattern=%s fusion_id=%s phases=%d',
                     redact(self.pattern, 40), redact(self.fusion_id, 80), len(plan))
            if self.pattern == 'single':
                self.notice(data.get('primaryModel') or data.get('followUpModel'), 'single')
        elif kind == 'session.fusion_route_failed':
            reason = str(data.get('reason') or '').lower()
            detail = str(data.get('errorMessage') or '').lower()
            if ('policy' in reason or 'tier' in reason
                    or any(marker in detail for marker in ('account policy', 'fusion tier', '403 forbidden'))):
                raise denied('Copilot Fusion routing was denied for this account', tier='tier' in reason)
            if data.get('fallbackModel'):
                self.pattern = 'route_failed'
                self.notice(data['fallbackModel'], 'router_fallback')
                # The fallback's own subsequent output is safe, not any
                # unattributed bytes received while its failed route was open.
                self.deferred.clear()
                self.resolve('direct', emit)
        elif kind == 'session.auto_mode_resolved':
            self.notice(data.get('chosenModel'), 'auto')
            if self.mode == 'routing' and self.pattern is None and not self.modern_route_started:
                self.pattern = 'auto'
                self.resolve('direct', emit)
        elif kind == 'assistant.fusion_phase_started':
            self.scope = data.get('conversationScope')
            self.notice(data.get('model'), data.get('role') or data.get('phaseKind') or 'phase')
        elif kind in {'assistant.fusion_phase_completed', 'assistant.fusion_phase_failed'}:
            if kind == 'assistant.fusion_phase_failed' and 'review' not in {
                    self.scope, data.get('conversationScope')}:
                self.phase_failure = data
            self.notice(data.get('model'), data.get('role') or data.get('phaseKind') or 'phase')
            self.scope = None
        elif kind == 'session.fusion_completed':
            self.completion = data
        elif kind == 'session.usage_info':
            tokens = data.get('currentTokens')
            if self.scope != 'review' and type(tokens) is int and tokens >= 0:
                self.root_tokens = tokens
        elif kind in {'assistant.message_delta', 'assistant.reasoning_delta', 'assistant.message'}:
            if self.mode == 'routing':
                self.deferred.append(event)
            elif self.mode == 'staged':
                if (kind == 'assistant.message' and fusion.get('conversationScope') == 'root'
                        and fusion.get('commitId')):
                    self.commit(event, data, fusion)
            elif fusion.get('conversationScope', self.scope) not in {None, 'root'}:
                return
            elif kind == 'assistant.message':
                # Every root message, tool-bearing and empty ones included, so
                # selection sees the same chunk sequence a staged commit would.
                # A rewritten message keeps its place with its latest content.
                key = data.get('messageId') or event.get('id')
                self.messages[object() if key is None else key] = self.chunk(data)
            elif isinstance(delta := data.get('deltaContent'), str) and delta:
                if kind == 'assistant.reasoning_delta':
                    self.reasoning.append(delta)
                    emit('reasoning_content', delta)
                else:
                    self.text += delta
                    emit('content', delta)

    def commit(self, event, data, fusion):
        # The commit replays the whole winning phase in event order, one
        # assistant.message per response chunk, tool-bearing chunks included.
        # Recorded, never dispatched: Hermes already ran the phase's tools.
        content = data.get('content') if isinstance(data.get('content'), str) else ''
        row = self.chunk(data, commit=fusion['commitId'], fusion=fusion.get('fusionId'), content=content)
        message_id = data.get('messageId') or event.get('id')
        if message_id is not None:
            key = (fusion['commitId'], message_id)
            seen = self.committed_ids.setdefault(key, row)
            if seen is not row:
                if (seen['fusion'], seen['content']) != (row['fusion'], row['content']):
                    raise self.commit_error()
                return
        self.committed.append(row)
        self.phase_failure = None

    def commit_error(self, commit=None, fusion_id=None):
        rows = self.committed
        log.info('Copilot SDK Fusion commit shape on 422: root_messages=%d with_tools=%d phases=%s '
                 'api_call_id=%d/%d chunk_index=%d/%d commit_match=%s fusion_match=%s',
                 len(rows), sum(r['tools'] for r in rows),
                 ','.join(sorted({r['phase'] if isinstance(r['phase'], str) and r['phase'] in PHASES
                                  else 'other' for r in rows if r['phase']})) or '-',
                 sum(r['call'] is not None for r in rows), len(rows),
                 sum(r['index'] is not None for r in rows), len(rows),
                 '-' if commit is None else sum(r['commit'] == commit for r in rows),
                 '-' if commit is None else sum(r['commit'] == commit and r['fusion'] == fusion_id for r in rows))
        return CopilotError('Copilot Fusion completed without an unambiguous committed root answer',
                            422, 'copilot_fusion_missing_commit', terminal=True)

    @classmethod
    def chunk(cls, data, **extra):
        # One root assistant.message as answer selection sees it, on every
        # path: its chunk position in its API call and its answer text.
        return {**extra, 'tools': bool(data.get('toolRequests')), 'phase': data.get('phase') or None,
                'call': data.get('apiCallId') or None, 'index': data.get('chunkIndex'),
                'count': data.get('chunkCount'), 'text': cls.answer_text(data)}

    @classmethod
    def answer_text(cls, data):
        # The one way an assistant.message's content becomes answer text, on
        # every path (direct, staged, a deferred route's replay, tool text):
        # a standalone reasoning chunk contributes none.
        content = data.get('content') if isinstance(data.get('content'), str) else ''
        return '' if cls.standalone_reasoning(data, content) else content

    @staticmethod
    def standalone_reasoning(data, content):
        # A Responses reasoning item that no message follows becomes its own
        # unphased, tool-free chunk carrying only that item as reasoningBlocks;
        # its content, if any, is the item's raw content[].text joined by
        # spaces. A message merged with a preceding reasoning item carries the
        # same blocks but its own text, so the metadata alone proves nothing.
        blocks = data.get('reasoningBlocks')
        if data.get('phase') or data.get('toolRequests') or not content or not isinstance(blocks, dict):
            return False
        items = blocks.get('blocks')
        if (blocks.get('provider') != 'openai-responses' or not isinstance(items, list) or len(items) != 1
                or not isinstance(items[0], dict) or items[0].get('type') != 'reasoning'
                or not isinstance(parts := items[0].get('content'), list)):
            return False
        return content == ' '.join(part['text'] if isinstance(part, dict) and isinstance(part.get('text'), str)
                                   else '' for part in parts)

    @staticmethod
    def selected(rows):
        # The one answer selection for every path (direct, a deferred route's
        # replay, staged commit), over the round's or commit's root messages.
        # The last root message is the answer. A tool-bearing one
        # leaves no text; a phased one is its own content; an unphased one
        # joins the contiguous chunks of its API call that end at it. A
        # Responses reply can end in standalone reasoning, projected as
        # unphased chunks after its final_answer in the same call; that final
        # answer still stands, and raw reasoning text is never answer text.
        def text(row):
            return row['text']

        last = rows[-1]
        if last['tools']:
            return ''
        if last['phase'] or not last['call'] or not isinstance(last['index'], int):
            return text(last)
        chunks = [last]
        for row in reversed(rows[:-1]):
            head = chunks[0]
            if (row['tools'] or row['call'] != head['call'] or row['count'] != head['count']
                    or not isinstance(row['index'], int) or row['index'] != head['index'] - 1):
                break
            if row['phase']:
                if row['phase'] == 'final_answer' and not any(text(c).strip() for c in chunks):
                    return text(row)
                break
            chunks.insert(0, row)
        return ''.join(text(row) for row in chunks)

    def no_answer(self, why):
        # A legitimate Fusion ending with no root text (handoff, background
        # continuation, a commit without a root answer). Withheld provisional
        # output is discarded. Never a 422, never a resend.
        log.info('Copilot SDK Fusion turn ended without a committed root answer (%s, pattern=%s, outcome=%s)',
                 why, redact(self.pattern, 40), redact((self.completion or {}).get('outcome'), 40))
        return '', None

    def answer(self, tool_message, *, has_tools, emit):
        # An explicit terminal Fusion outcome wins on every route (Single
        # reports failed and cancelled itself), before partial or deferred
        # text can become a successful or empty stop. Only a staged commit
        # also requires the outcome to be present.
        done = self.completion or {}
        outcome = str(done.get('outcome') or '').lower()
        if outcome in CANCELLED:
            raise CopilotError('Copilot SDK turn was aborted', 400, 'copilot_aborted', terminal=True)
        if done and outcome != 'completed' and (outcome or self.mode == 'staged'):
            raise map_error(event={'data': done})
        if self.mode == 'routing':
            if not has_tools and self.deferred:
                self.deferred.clear()
                return self.no_answer('unattributed routing output')
            return None, None
        if self.mode == 'staged':
            if has_tools:
                return None, None
            if self.phase_failure is not None and not done:
                raise map_error(event={'data': self.phase_failure})
            commit, fusion_id = done.get('commitId'), done.get('fusionId') or self.fusion_id
            # Validate before selecting: a root message of this commit or of
            # this Fusion must carry both IDs. One under another commit ID is
            # contradictory, not filtered away into an empty stop.
            rows = [row for row in self.committed if done and commit is not None and (
                row['commit'] == commit or fusion_id is not None and row['fusion'] == fusion_id)]
            if any((row['commit'], row['fusion']) != (commit, fusion_id) for row in rows):
                raise self.commit_error(commit, fusion_id)
            if not rows:
                return self.no_answer('completed without root answer' if done else 'no fusion_completed')
            if not (answer := self.selected(rows)).strip():
                return self.no_answer('last committed message has no text')
            emit('content', answer)
            return answer, None
        rows = list(self.messages.values())
        content = tool_message if has_tools else self.selected(rows) if rows else None
        if content and content.startswith(self.text):
            if suffix := content[len(self.text):]:
                emit('content', suffix)
        elif self.text:
            # Streaming cannot retract bytes. Keep Hermes and the session's
            # canonical transcript aligned if the SDK rewrites the full row.
            content = self.text
        return content, ''.join(self.reasoning) or None
