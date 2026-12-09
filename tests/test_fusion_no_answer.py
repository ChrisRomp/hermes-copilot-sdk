"""Fusion turns that end without a final text answer (docs/DESIGN.md contract).

Synthetic, redacted event sequences: one per row of the outcome table.
"""
import pytest

from copilot_sdk.errors import CopilotError
from copilot_sdk.turn import Turn


def event(kind, **data):
    return {'type': kind, 'data': data}


ROOT = {'commitId': 'c1', 'fusionId': 'f1', 'conversationScope': 'root'}


def committed(text, message_id='m1', **fusion):
    return event('assistant.message', content=text, messageId=message_id, fusion={**ROOT, **fusion})


def completed(outcome='completed', **extra):
    return event('session.fusion_completed', outcome=outcome, fusionId='f1', commitId='c1', **extra)


def staged(*events, names=()):
    turn = Turn(names, awaiting_route=True)
    emitted = []
    turn.emit = lambda *parts: emitted.append(parts)
    prefix = [event('session.fusion_resolved', pattern='cascade', fusionId='f1'),
              event('assistant.fusion_phase_started', role='solver', conversationScope='root'),
              event('assistant.message_delta', deltaContent='provisional draft')]
    for row in prefix + list(events):
        turn.observe(row)
    return turn, emitted


def is_422(exc):
    return exc.value.code == 'copilot_fusion_missing_commit' and exc.value.status_code == 422


def test_cancel_via_idle_without_fusion_completed_is_aborted():
    with pytest.raises(CopilotError) as exc:
        staged(event('session.idle', aborted=True))
    assert exc.value.code == 'copilot_aborted'


@pytest.mark.parametrize('outcome', ['cancelled', 'aborted'])
def test_cancelled_fusion_completed_is_aborted_not_422(outcome):
    turn, emitted = staged(completed(outcome))
    with pytest.raises(CopilotError) as exc:
        turn.finish('fusion', idle=True)
    assert exc.value.code == 'copilot_aborted' and not emitted


def test_session_error_is_runtime_error_not_422():
    turn, _ = staged(event('session.error', errorType='rate_limit', message='429 rate limited', statusCode=429))
    with pytest.raises(CopilotError) as exc:
        turn.finish('fusion', idle=True)
    assert not is_422(exc) and exc.value.status_code == 429


def test_failed_fusion_outcome_is_runtime_error_not_422():
    turn, _ = staged(completed('failed', errorMessage='503 upstream unavailable'))
    with pytest.raises(CopilotError) as exc:
        turn.finish('fusion', idle=True)
    assert not is_422(exc)


def test_failed_phase_without_later_commit_is_runtime_error():
    turn, _ = staged(event('assistant.fusion_phase_failed', conversationScope='root',
                           errorMessage='500 internal error'))
    with pytest.raises(CopilotError) as exc:
        turn.finish('fusion', idle=True)
    assert not is_422(exc)


def test_failed_phase_followed_by_commit_returns_that_answer():
    turn, emitted = staged(event('assistant.fusion_phase_failed', conversationScope='root', errorMessage='500'),
                           committed('final'), completed())
    response, _ = turn.finish('fusion', idle=True)
    assert response.choices[0].message.content == 'final' and emitted == [('content', 'final')]


def test_review_phase_failure_is_not_a_turn_failure():
    turn, _ = staged(event('assistant.fusion_phase_failed', conversationScope='review', errorMessage='500'))
    response, _ = turn.finish('fusion', idle=True)
    assert response.choices[0].message.content == ''


def test_ends_on_tool_requests_returns_them():
    request = {'toolCallId': 'call-1', 'name': 'read_file', 'arguments': {'path': 'a.txt'}}
    turn, emitted = staged(
        event('assistant.message', content='', messageId='t1', toolRequests=[request]),
        event('external_tool.requested', requestId='r1', toolCallId='call-1', toolName='read_file',
              arguments={'path': 'a.txt'}, hasHandler=False),
        names={'read_file'})
    response, batch = turn.finish('fusion', idle=False)
    assert [r.name for r in batch] == ['read_file']
    assert response.choices[0].finish_reason == 'tool_calls' and not emitted


def test_two_different_committed_answers_last_wins():
    # The commit replays the whole winning phase; the runtime's answer is its
    # last root message, not a conflict.
    turn, emitted = staged(committed('one', 'm1'), committed('two', 'm2'), completed())
    assert turn.finish('fusion', idle=True)[0].choices[0].message.content == 'two'
    assert emitted == [('content', 'two')]


def chunk(mid, content='', tools=(), phase=None, call=None, idx=None, cnt=None, **fusion):
    data = {'messageId': mid, 'content': content, 'fusion': {**ROOT, **fusion},
            'toolRequests': [{'toolCallId': t, 'name': 'terminal', 'arguments': {}} for t in tools]}
    if phase:
        data['phase'] = phase
    if call:
        data.update(apiCallId=call, chunkIndex=idx, chunkCount=cnt)
    return event('assistant.message', **data)


def continuation(*replay):
    # A continuation rebuilt on rewritten history (no awaiting route) that the
    # runtime re-routes into a fresh cascade whose repair phase commits.
    turn = Turn({'terminal'}, awaiting_route=False, auto_resolved=True)
    emitted = []
    turn.emit = lambda *parts: emitted.append(parts)
    stream = [event('session.fusion_resolved', pattern='cascade', fusionId='f1',
                    phasePlan=[{'kind': 'primary'}, {'kind': 'judge'}, {'kind': 'repair'}]),
              event('assistant.fusion_phase_started', role='repair', conversationScope='root'),
              event('assistant.message_delta', deltaContent='provisional repair text (withheld)'),
              *replay, completed()]
    for row in stream:
        turn.observe(row)
    response, batch = turn.finish('fusion-max', idle=True)
    assert not batch and response.choices[0].finish_reason == 'stop' and not response.choices[0].message.tool_calls
    return response.choices[0].message.content, emitted


@pytest.mark.parametrize('replay', [
    pytest.param([chunk('m1', 'Checking the config first.', phase='commentary', call='a1', idx=0, cnt=2),
                  chunk('m2', tools=['t1'], call='a1', idx=1, cnt=2),
                  chunk('m3', 'Now applying the fix.', phase='commentary', call='a2', idx=0, cnt=2),
                  chunk('m4', tools=['t2', 't3'], call='a2', idx=1, cnt=2),
                  chunk('m5', 'FINAL ANSWER', phase='final_answer', call='a3', idx=0, cnt=1)],
                 id='phased-commentary-then-final-answer'),
    pytest.param([chunk('m1', 'Let me look.', call='a1', idx=0, cnt=2),
                  chunk('m2', tools=['t1'], call='a1', idx=1, cnt=2),
                  chunk('m3', 'FINAL ANSWER', call='a2', idx=0, cnt=1)],
                 id='unphased-intermediate-then-final'),
    pytest.param([chunk('m1', tools=['t1'], call='a1', idx=0, cnt=1),
                  chunk('m2', 'FINAL ', call='a2', idx=0, cnt=2),
                  chunk('m3', 'ANSWER', call='a2', idx=1, cnt=2)],
                 id='unphased-final-split-in-two-chunks'),
])
def test_multi_message_commit_answers_with_the_runtime_rule(replay):
    content, emitted = continuation(*replay)
    assert content == 'FINAL ANSWER' and emitted == [('content', 'FINAL ANSWER')]


def test_unphased_answer_joins_only_its_own_contiguous_chunks():
    # The runtime's staging test: an earlier call's text stays out, and an
    # empty reasoning chunk between the final call's chunks keeps them joined.
    content, _ = continuation(chunk('m1', 'Unfinished earlier reply', call='cut', idx=0, cnt=3),
                              chunk('m2', 'First paragraph. ', call='end', idx=0, cnt=3),
                              chunk('m3', '', call='end', idx=1, cnt=3),
                              chunk('m4', 'Last paragraph.', call='end', idx=2, cnt=3))
    assert content == 'First paragraph. Last paragraph.'


def reasoning_tail(mid, call, idx, cnt):
    # SDK 2.0.9 Responses splits a trailing standalone reasoning item into its
    # own choice: an empty, unphased assistant.message of the same API call.
    row = chunk(mid, call=call, idx=idx, cnt=cnt)
    row['data']['reasoningText'] = 'synthetic reasoning, never an answer'
    return row


@pytest.mark.parametrize('replay', [
    pytest.param([chunk('m1', 'FINAL ANSWER', phase='final_answer', call='a1', idx=0, cnt=2),
                  reasoning_tail('m2', 'a1', 1, 2)], id='one-reasoning-tail'),
    pytest.param([chunk('m1', 'Checking.', phase='commentary', call='a1', idx=0, cnt=4),
                  chunk('m2', 'FINAL ANSWER', phase='final_answer', call='a1', idx=1, cnt=4),
                  reasoning_tail('m3', 'a1', 2, 4), reasoning_tail('m4', 'a1', 3, 4)],
                 id='commentary-final-then-two-reasoning-tails'),
])
def test_final_answer_survives_a_same_call_reasoning_tail(replay):
    content, emitted = continuation(*replay)
    assert content == 'FINAL ANSWER' and emitted == [('content', 'FINAL ANSWER')]


@pytest.mark.parametrize('replay', [
    pytest.param([chunk('m1', 'Checking the config.', phase='commentary', call='a1', idx=0, cnt=2),
                  reasoning_tail('m2', 'a1', 1, 2)], id='commentary-is-never-the-answer'),
    pytest.param([chunk('m1', 'Earlier final.', phase='final_answer', call='a1', idx=0, cnt=1),
                  reasoning_tail('m2', 'a2', 0, 1)], id='empty-final-from-a-separate-call'),
    pytest.param([chunk('m1', 'Earlier final.', phase='final_answer', call='a1', idx=0, cnt=3),
                  reasoning_tail('m2', 'a1', 2, 3)], id='non-consecutive-chunk'),
    pytest.param([chunk('m1', 'Earlier final.', phase='final_answer', call='a1', idx=0, cnt=2),
                  reasoning_tail('m2', 'a1', 1, 3)], id='different-chunk-count'),
    pytest.param([chunk('m1', 'Earlier final.', phase='final_answer', call='a1', idx=0, cnt=2),
                  chunk('m2', tools=['t1'], call='a1', idx=1, cnt=2)], id='tool-bearing-tail'),
])
def test_reasoning_tail_does_not_revive_other_text(replay):
    content, emitted = continuation(*replay)
    assert content == '' and not emitted


RAW = 'synthetic raw reasoning text'


def responses_reasoning(row, *texts):
    # The pinned Responses converter (sdk-2.0.9) projects a reasoning item as
    # reasoningBlocks [item]; a standalone one also flattens its raw
    # content[].text, joined by spaces, into the chunk's content. A message
    # merged with its preceding reasoning item carries the same metadata.
    item = {'type': 'reasoning', 'id': 'rs-' + row['data']['messageId'], 'summary': []}
    if texts:
        item['content'] = [{'type': 'reasoning_text', 'text': t} for t in texts]
    row['data'].update(reasoningOpaque=item['id'],
                       reasoningBlocks={'provider': 'openai-responses', 'blocks': [item]})
    return row


def raw_tail(mid, call, idx, cnt, *texts):
    texts = texts or (RAW,)
    return responses_reasoning(chunk(mid, ' '.join(texts), call=call, idx=idx, cnt=cnt), *texts)


@pytest.mark.parametrize('replay', [
    pytest.param([chunk('m1', 'FINAL ANSWER', phase='final_answer', call='a1', idx=0, cnt=2),
                  raw_tail('m2', 'a1', 1, 2)], id='contentful-reasoning-tail'),
    pytest.param([chunk('m1', 'FINAL ANSWER', phase='final_answer', call='a1', idx=0, cnt=4),
                  raw_tail('m2', 'a1', 1, 4, 'part one', 'part two'),
                  responses_reasoning(chunk('m3', call='a1', idx=2, cnt=4)),
                  raw_tail('m4', 'a1', 3, 4)], id='several-contentful-and-empty-tails'),
    pytest.param([raw_tail('m0', 'a1', 0, 3),
                  responses_reasoning(chunk('m1', 'FINAL ANSWER', phase='final_answer', call='a1', idx=1, cnt=3),
                                      RAW),
                  raw_tail('m2', 'a1', 2, 3)], id='reasoning-before-and-after-final'),
])
def test_contentful_reasoning_tail_never_replaces_the_final_answer(replay):
    content, emitted = continuation(*replay)
    assert content == 'FINAL ANSWER' and emitted == [('content', 'FINAL ANSWER')]
    assert RAW not in str(emitted)


@pytest.mark.parametrize('attached', [(), (RAW,)], ids=['no-reasoning', 'attached-reasoning'])
def test_newer_ordinary_unphased_answer_still_wins(attached):
    # Reasoning metadata alone is not proof of a standalone reasoning chunk.
    newer = chunk('m2', 'NEWER ANSWER', call='a1', idx=1, cnt=2)
    if attached:
        responses_reasoning(newer, *attached)
    content, emitted = continuation(chunk('m1', 'Older final.', phase='final_answer', call='a1', idx=0, cnt=2),
                                    newer)
    assert content == 'NEWER ANSWER' and emitted == [('content', 'NEWER ANSWER')]


def test_unphased_answer_excludes_a_same_call_contentful_reasoning_tail():
    content, emitted = continuation(chunk('m1', 'FINAL ANSWER', call='a1', idx=0, cnt=2), raw_tail('m2', 'a1', 1, 2))
    assert content == 'FINAL ANSWER' and emitted == [('content', 'FINAL ANSWER')]


@pytest.mark.parametrize('replay', [
    pytest.param([chunk('m1', 'Checking the config.', phase='commentary', call='a1', idx=0, cnt=2),
                  raw_tail('m2', 'a1', 1, 2)], id='commentary-is-never-the-answer'),
    pytest.param([chunk('m1', 'Earlier final.', phase='final_answer', call='a1', idx=0, cnt=1),
                  raw_tail('m2', 'a2', 0, 1)], id='separate-call'),
    pytest.param([chunk('m1', 'Earlier final.', phase='final_answer', call='a1', idx=0, cnt=3),
                  raw_tail('m2', 'a1', 2, 3)], id='non-consecutive-chunk'),
    pytest.param([chunk('m1', 'Earlier final.', phase='final_answer', call='a1', idx=0, cnt=2),
                  raw_tail('m2', 'a1', 1, 3)], id='different-chunk-count'),
    pytest.param([chunk('m1', 'Earlier final.', phase='final_answer'), raw_tail('m2', None, None, None)],
                 id='no-call-metadata'),
])
def test_contentful_reasoning_tail_is_never_emitted_or_revives_other_text(replay):
    content, emitted = continuation(*replay)
    assert content == '' and not emitted


def test_last_committed_message_with_tools_is_empty_stop(caplog):
    with caplog.at_level('INFO', logger='copilot_sdk.output'):
        content, emitted = continuation(chunk('m1', 'Earlier text.', call='a1', idx=0, cnt=1),
                                        chunk('m2', 'Running it.', call='a2', idx=0, cnt=2),
                                        chunk('m3', tools=['t1'], call='a2', idx=1, cnt=2))
    assert content == '' and not emitted
    assert 'without a committed root answer' in caplog.text and 'shape on 422' not in caplog.text


def test_cascade_repair_considers_only_committed_messages():
    # Primary-phase messages arrive live without a commitId; only the repair's
    # commit replay counts.
    content, emitted = continuation(chunk('p1', 'Primary draft.', commitId=None),
                                    chunk('p2', tools=['t1'], commitId=None),
                                    chunk('p3', 'Primary final.', commitId=None),
                                    chunk('r1', 'Repair commentary.', call='b1', idx=0, cnt=2),
                                    chunk('r2', tools=['t2'], call='b1', idx=1, cnt=2),
                                    chunk('r3', 'Repair final.', call='b2', idx=0, cnt=1))
    assert content == 'Repair final.' and emitted == [('content', 'Repair final.')]


def test_422_logs_the_commit_shape_as_counts_only(caplog):
    with caplog.at_level('INFO', logger='copilot_sdk.output'):
        turn, _ = staged(chunk('m1', 'secret commentary', phase='commentary', call='api-secret', idx=0, cnt=2),
                         chunk('m2', tools=['t1'], call='api-secret', idx=1, cnt=2),
                         chunk('m3', 'secret answer', fusionId='other'), completed())
        with pytest.raises(CopilotError) as exc:
            turn.finish('fusion', idle=True)
    assert is_422(exc)
    lines = [r.getMessage() for r in caplog.records if 'shape on 422' in r.getMessage()]
    assert lines == ['Copilot SDK Fusion commit shape on 422: root_messages=3 with_tools=1 phases=commentary '
                     'api_call_id=2/3 chunk_index=2/3 commit_match=3 fusion_match=2']
    for private in ('secret', 'api-secret', 'c1', 'f1', 'other', 'm1', 'm3', 't1'):
        assert private not in lines[0]


@pytest.mark.parametrize('rewrite', [False, True], ids=['fusion-id-contradiction', 'rewritten-message-id'])
def test_422_logs_only_fixed_phase_categories(caplog, rewrite):
    # Upstream phase is an arbitrary string (AssistantMessageData.phase is
    # str | None). Synthetic token- and label-shaped values, not credentials.
    marker = 'gh' + 'u_' + 'z' * 30
    stream = [chunk('m1', 'text', phase='final_answer'), chunk('m2', 'text', phase=marker),
              chunk('m3', 'text', phase='private_label'), chunk('m4', 'text', phase='commentary')]
    stream.append(chunk('m4', 'rewritten', phase='commentary') if rewrite
                  else chunk('m5', 'text', phase='final_answer', fusionId='f2'))
    with caplog.at_level('INFO', logger='copilot_sdk.output'), pytest.raises(CopilotError) as exc:
        turn, _ = staged(*stream, completed())
        turn.finish('fusion', idle=True)
    assert is_422(exc) and exc.value.terminal
    lines = [r.getMessage() for r in caplog.records if 'shape on 422' in r.getMessage()]
    assert len(lines) == 1 and 'phases=commentary,final_answer,other ' in lines[0]
    assert 'root_messages=%d ' % (4 if rewrite else 5) in lines[0]
    for private in (marker, 'private_label', 'text', 'rewritten', 'm1', 'f2'):
        assert private not in lines[0]


def test_same_answer_committed_twice_is_not_a_conflict():
    turn, _ = staged(committed('same', 'm1'), committed('same', 'm2'), completed())
    assert turn.finish('fusion', idle=True)[0].choices[0].message.content == 'same'


def test_same_message_rewritten_is_422():
    with pytest.raises(CopilotError) as exc:
        staged(committed('one', 'm1'), committed('changed', 'm1'))
    assert is_422(exc)


def test_commit_contradicting_fusion_completed_is_422():
    turn, _ = staged(committed('one', fusionId='other'), completed())
    with pytest.raises(CopilotError) as exc:
        turn.finish('fusion', idle=True)
    assert is_422(exc)


@pytest.mark.parametrize('rows', [
    pytest.param([committed('stale', commitId='c0')], id='only-another-commit'),
    pytest.param([committed('stale', 'm0', commitId='c0'), committed('final')], id='another-commit-then-ours'),
    pytest.param([committed('final'), committed('later', 'm2', commitId='c0')], id='ours-then-another-commit'),
])
def test_commit_id_contradicting_fusion_completed_is_422(rows):
    # A root message of this Fusion under another commit ID is contradictory,
    # never filtered away into an empty stop that Hermes could nudge or resend.
    turn, emitted = staged(*rows, completed())
    with pytest.raises(CopilotError) as exc:
        turn.finish('fusion', idle=True)
    assert is_422(exc) and not emitted


def test_another_fusion_s_commit_is_not_this_turn_s_answer():
    turn, emitted = staged(committed('earlier', 'm0', commitId='c0', fusionId='f0'), committed('final'), completed())
    assert turn.finish('fusion', idle=True)[0].choices[0].message.content == 'final'
    assert emitted == [('content', 'final')]


def test_exactly_one_commit_is_the_answer():
    turn, emitted = staged(committed('final'), completed())
    response, _ = turn.finish('fusion', idle=True)
    assert response.choices[0].message.content == 'final' and emitted == [('content', 'final')]


@pytest.mark.parametrize('tail', [
    pytest.param([completed()], id='completed-no-root-answer'),
    pytest.param([], id='no-fusion-completed'),
    pytest.param([committed('stale', commitId='c0')], id='no-fusion-completed-with-commit'),
])
def test_no_root_text_is_empty_stop_message(tail, caplog):
    with caplog.at_level('INFO', logger='copilot_sdk.output'):
        turn, emitted = staged(*tail)
        response, batch = turn.finish('fusion', idle=True)
    choice = response.choices[0]
    assert not batch and choice.message.content == '' and choice.finish_reason == 'stop'
    assert not choice.message.tool_calls and not emitted
    assert 'without a committed root answer' in caplog.text


def test_routing_unattributed_output_is_empty_not_422():
    turn = Turn(awaiting_route=True)
    turn.observe(event('session.fusion_route_started'))
    turn.observe(event('assistant.message_delta', deltaContent='unattributed'))
    response, _ = turn.finish('fusion', idle=True)
    assert response.choices[0].message.content == ''


@pytest.mark.parametrize('plan', [[], [{'kind': 'primary', 'role': 'solver', 'scope': 'root', 'conditional': False}]],
                         ids=['no-plan', 'plan'])
def test_single_answers_without_a_commit_whatever_its_plan(plan):
    # Fusion Single runs the ordinary root loop and never stages a commit
    # (runtime answer #8); a listed phase must not make its answer an empty stop.
    turn = Turn(awaiting_route=True)
    emitted = []
    turn.emit = lambda *parts: emitted.append(parts)
    for row in (event('session.fusion_resolved', pattern='single', fusionId='f1', phasePlan=plan),
                event('assistant.message_delta', deltaContent='answer'),
                event('assistant.message', content='answer', messageId='m1')):
        turn.observe(row)
    assert turn.output.mode == 'direct'
    response, batch = turn.finish('fusion', idle=True)
    assert not batch and response.choices[0].message.content == 'answer'
    assert response.choices[0].finish_reason == 'stop' and emitted == [('content', 'answer')]


# Fusion failures carry their text in errorMessage (fusion_completed, a failed
# phase); a quota, rate-limit or policy refusal stays terminal, never a 503.
@pytest.mark.parametrize('tail, status, code', [
    pytest.param([completed('failed', errorMessage='429 Too Many Requests')], 429, 'rate_limit_exceeded',
                 id='completed-rate-limit'),
    pytest.param([completed('failed', errorMessage='402 Payment Required: quota exhausted')], 402,
                 'insufficient_quota', id='completed-quota'),
    pytest.param([completed('failed', failureReason='quota')], 402, 'insufficient_quota',
                 id='completed-quota-reason'),
    pytest.param([completed('failed', errorMessage='Model is not enabled by your organization policy')], 403,
                 'copilot_account_policy', id='completed-policy'),
    pytest.param([event('assistant.fusion_phase_failed', conversationScope='root', reason='error',
                        errorMessage='429 rate limited')], 429, 'rate_limit_exceeded', id='phase-rate-limit'),
    pytest.param([event('assistant.fusion_phase_failed', conversationScope='root', reason='error',
                        errorMessage='quota exceeded (402)')], 402, 'insufficient_quota', id='phase-quota'),
])
def test_fusion_failure_text_is_classified_terminal(tail, status, code):
    from copilot_sdk.errors import classify

    turn, emitted = staged(*tail)
    with pytest.raises(CopilotError) as exc:
        turn.finish('fusion', idle=True)
    error = exc.value
    assert (error.status_code, error.code, error.terminal) == (status, code, True) and not emitted
    hint = classify(error, status_code=error.status_code)
    assert hint['retryable'] is False and hint['should_rotate_credential'] is False


# The same standalone reasoning chunk reaches the direct (non-staged) answer
# path in fixed-model and Fusion Single turns, before or after the route
# resolves. It is never the answer there either.
def plain(row):
    row['data'].pop('fusion', None)
    return row


def direct(*replay, route=None, deltas=()):
    # route None: a fixed model. 'single-before'/'single-after': the replay
    # arrives while the route is open (deferred) or after Single resolves.
    turn = Turn({'terminal'}, awaiting_route=route is not None)
    emitted = []
    turn.emit = lambda *parts: emitted.append(parts)
    resolved = [event('session.fusion_resolved', pattern='single', phasePlan=[], fusionId='turn')]
    body = [*deltas, *(plain(row) for row in replay)]
    stream = (body + resolved if route == 'single-before' else resolved + body if route else body)
    for row in stream:
        turn.observe(row)
    response, batch = turn.finish('fixed', idle=True)
    return response, batch, emitted


ROUTES = [pytest.param(None, id='fixed'), pytest.param('single-after', id='single'),
          pytest.param('single-before', id='single-deferred')]


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('replay', [
    pytest.param([chunk('m1', 'FINAL ANSWER', call='a1', idx=0, cnt=2), raw_tail('m2', 'a1', 1, 2)],
                 id='reasoning-tail'),
    pytest.param([raw_tail('m0', 'a1', 0, 2), chunk('m1', 'FINAL ANSWER', call='a1', idx=1, cnt=2)],
                 id='reasoning-before'),
    pytest.param([chunk('m1', 'FINAL ANSWER', phase='final_answer', call='a1', idx=0, cnt=3),
                  raw_tail('m2', 'a1', 1, 3, 'part one', 'part two'), raw_tail('m3', 'a1', 2, 3)],
                 id='several-tails'),
])
def test_direct_reasoning_chunk_never_replaces_the_answer(route, replay):
    response, _, emitted = direct(*replay, route=route)
    assert response.choices[0].message.content == 'FINAL ANSWER'
    assert emitted == [('content', 'FINAL ANSWER')] and RAW not in str(emitted)


@pytest.mark.parametrize('route', ROUTES)
def test_direct_reasoning_chunk_alone_is_never_the_answer(route):
    with pytest.raises(CopilotError) as exc:
        direct(raw_tail('m1', 'a1', 0, 1), route=route)
    assert exc.value.code == 'empty_response'


@pytest.mark.parametrize('route', ROUTES)
def test_direct_streamed_answer_survives_a_reasoning_tail(route):
    response, _, emitted = direct(chunk('m1', 'FINAL ANSWER', call='a1', idx=0, cnt=2), raw_tail('m2', 'a1', 1, 2),
                                  route=route, deltas=[event('assistant.message_delta', deltaContent='FINAL ANSWER')])
    assert response.choices[0].message.content == 'FINAL ANSWER'
    assert emitted == [('content', 'FINAL ANSWER')]


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('attached', [(), (RAW,)], ids=['no-reasoning', 'attached-reasoning'])
def test_direct_unphased_answer_with_reasoning_metadata_is_kept(route, attached):
    answer = chunk('m1', 'ORDINARY ANSWER', call='a1', idx=0, cnt=1)
    if attached:
        responses_reasoning(answer, *attached)
    response, _, emitted = direct(answer, route=route)
    assert response.choices[0].message.content == 'ORDINARY ANSWER'
    assert emitted == [('content', 'ORDINARY ANSWER')]


# An unphased reply split into chunks of one API call is the whole reply on
# the direct path too, assembled by the staged path's rule, not its last chunk.
@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('replay', [
    pytest.param(lambda: [chunk('m1', 'FINAL ', call='a1', idx=0, cnt=2),
                          chunk('m2', 'ANSWER', call='a1', idx=1, cnt=2)], id='two-chunks'),
    pytest.param(lambda: [chunk('m1', 'FINAL ', call='a1', idx=0, cnt=3),
                          chunk('m2', 'ANSWER', call='a1', idx=1, cnt=3), raw_tail('m3', 'a1', 2, 3)],
                 id='contentful-reasoning-tail'),
    pytest.param(lambda: [chunk('m1', 'FINAL ', call='a1', idx=0, cnt=3),
                          chunk('m2', 'ANSWER', call='a1', idx=1, cnt=3), reasoning_tail('m3', 'a1', 2, 3)],
                 id='empty-reasoning-tail'),
    pytest.param(lambda: [chunk('m0', 'Unfinished earlier reply', call='cut', idx=0, cnt=3),
                          chunk('m1', 'FINAL ', call='a1', idx=0, cnt=3), chunk('m2', '', call='a1', idx=1, cnt=3),
                          chunk('m3', 'ANSWER', call='a1', idx=2, cnt=3)], id='only-its-own-contiguous-chunks'),
])
def test_direct_joins_the_same_call_chunks_of_its_answer(route, replay):
    response, _, emitted = direct(*replay(), route=route)
    assert response.choices[0].message.content == 'FINAL ANSWER'
    assert emitted == [('content', 'FINAL ANSWER')] and RAW not in str(emitted)


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('tail', [(), ('raw',)], ids=['no-tail', 'reasoning-tail'])
def test_direct_streamed_chunked_answer_is_not_emitted_twice(route, tail):
    replay = [chunk('m1', 'FINAL ', call='a1', idx=0, cnt=3), chunk('m2', 'ANSWER', call='a1', idx=1, cnt=3)]
    replay += [raw_tail('m3', 'a1', 2, 3)] if tail else []
    deltas = [event('assistant.message_delta', deltaContent=text) for text in ('FINAL ', 'ANSWER')]
    response, _, emitted = direct(*replay, route=route, deltas=deltas)
    assert response.choices[0].message.content == 'FINAL ANSWER'
    assert emitted == [('content', 'FINAL '), ('content', 'ANSWER')]


# The direct, deferred (replayed once the route resolves) and staged paths
# select a reply's answer with one routine: the same root messages yield the
# same answer on every route, or none on every route.
CORPUS = {
    'phased-final': lambda: [chunk('m1', 'Checking.', phase='commentary', call='a1', idx=0, cnt=2),
                             chunk('m2', tools=['t1'], call='a1', idx=1, cnt=2),
                             chunk('m3', 'FINAL ANSWER', phase='final_answer', call='a2', idx=0, cnt=1)],
    'unphased-split': lambda: [chunk('m1', 'FINAL ', call='a2', idx=0, cnt=2),
                               chunk('m2', 'ANSWER', call='a2', idx=1, cnt=2)],
    'contiguous-only': lambda: [chunk('m1', 'Unfinished', call='cut', idx=0, cnt=3),
                                chunk('m2', 'First. ', call='end', idx=0, cnt=3),
                                chunk('m3', '', call='end', idx=1, cnt=3), chunk('m4', 'Last.', call='end', idx=2, cnt=3)],
    'final-then-empty-tail': lambda: [chunk('m1', 'FINAL ANSWER', phase='final_answer', call='a1', idx=0, cnt=2),
                                      reasoning_tail('m2', 'a1', 1, 2)],
    'final-then-raw-tails': lambda: [chunk('m1', 'FINAL ANSWER', phase='final_answer', call='a1', idx=0, cnt=3),
                                     raw_tail('m2', 'a1', 1, 3, 'part one', 'part two'), raw_tail('m3', 'a1', 2, 3)],
    'unphased-raw-tail': lambda: [chunk('m1', 'FINAL ANSWER', call='a1', idx=0, cnt=2), raw_tail('m2', 'a1', 1, 2)],
    'newer-unphased': lambda: [chunk('m1', 'Older.', phase='final_answer', call='a1', idx=0, cnt=2),
                               responses_reasoning(chunk('m2', 'NEWER', call='a1', idx=1, cnt=2), RAW)],
    'commentary-only': lambda: [chunk('m1', 'Checking.', phase='commentary', call='a1', idx=0, cnt=2),
                                raw_tail('m2', 'a1', 1, 2)],
    'tail-of-other-call': lambda: [chunk('m1', 'Earlier.', phase='final_answer', call='a1', idx=0, cnt=1),
                                   raw_tail('m2', 'a2', 0, 1)],
    'tool-bearing-last': lambda: [chunk('m1', 'Earlier.', phase='final_answer', call='a1', idx=0, cnt=2),
                                  chunk('m2', tools=['t1'], call='a1', idx=1, cnt=2)],
}


def direct_answer(replay, route):
    try:
        response, batch, emitted = direct(*replay, route=route)
    except CopilotError as exc:
        # The direct path's no-answer ending is empty_response, staged's an empty stop.
        assert exc.code == 'empty_response'
        return '', []
    assert not batch
    return response.choices[0].message.content, emitted


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('name', CORPUS)
def test_direct_and_staged_paths_select_the_same_answer(name, route):
    staged_content, staged_emitted = continuation(*CORPUS[name]())
    assert direct_answer(CORPUS[name](), route) == (staged_content, staged_emitted)


def test_every_answer_path_selects_through_one_routine(monkeypatch):
    from copilot_sdk.output import Output
    calls = []
    select = Output.selected
    monkeypatch.setattr(Output, 'selected', staticmethod(lambda rows: calls.append(len(rows)) or select(rows)))
    continuation(*CORPUS['unphased-split']())
    for route in ROUTES:
        direct(*CORPUS['unphased-split'](), route=route.values[0])
    assert calls == [2, 2, 2, 2]


# A terminal fusion_completed outcome is reported on every Fusion route, not
# only staged ones: Single reports failed or cancelled itself, and partial or
# deferred text must not turn either into a successful (or empty) stop.
def unstaged(route, *tail, names=()):
    turn = Turn(names, awaiting_route=True)
    emitted = []
    turn.emit = lambda *parts: emitted.append(parts)
    single = event('session.fusion_resolved', pattern='single', phasePlan=[], fusionId='f1')
    text = [event('assistant.message_delta', deltaContent='partial'),
            event('assistant.message', content='partial', messageId='m1')]
    head = {'single': [single, *text], 'single-deferred': [*text, single],
            'routing': [event('session.fusion_route_started'), *text]}[route]
    for row in head + list(tail):
        turn.observe(row)
    return turn, emitted


UNSTAGED = ['single', 'single-deferred', 'routing']


@pytest.mark.parametrize('route', UNSTAGED)
@pytest.mark.parametrize('outcome', ['cancelled', 'aborted'])
def test_unstaged_cancelled_fusion_completed_is_aborted(route, outcome):
    turn, _ = unstaged(route, completed(outcome))
    with pytest.raises(CopilotError) as exc:
        turn.finish('fusion', idle=True)
    assert exc.value.code == 'copilot_aborted' and exc.value.terminal


@pytest.mark.parametrize('route', UNSTAGED)
@pytest.mark.parametrize('extra, status, code', [
    pytest.param({'errorMessage': '429 Too Many Requests'}, 429, 'rate_limit_exceeded', id='rate-limit'),
    pytest.param({'failureReason': 'quota'}, 402, 'insufficient_quota', id='quota-reason'),
    pytest.param({'errorMessage': 'Model is not enabled by your organization policy'}, 403,
                 'copilot_account_policy', id='policy'),
])
def test_unstaged_failed_fusion_completed_is_classified(route, extra, status, code):
    turn, _ = unstaged(route, completed('failed', **extra))
    with pytest.raises(CopilotError) as exc:
        turn.finish('fusion', idle=True)
    assert (exc.value.status_code, exc.value.code, exc.value.terminal) == (status, code, True)


@pytest.mark.parametrize('route', UNSTAGED)
def test_unstaged_failure_is_not_an_empty_response(route):
    turn, _ = unstaged(route, completed('failed', errorMessage='500 internal error'))
    with pytest.raises(CopilotError) as exc:
        turn.finish('fusion', idle=True)
    assert exc.value.code not in {'empty_response', 'copilot_fusion_missing_commit'}


def test_routing_failure_without_output_is_classified():
    turn = Turn(awaiting_route=True)
    turn.observe(event('session.fusion_route_started'))
    turn.observe(completed('failed', errorMessage='429 rate limited'))
    with pytest.raises(CopilotError) as exc:
        turn.finish('fusion', idle=True)
    assert exc.value.code == 'rate_limit_exceeded'


@pytest.mark.parametrize('route', ['single', 'single-deferred'])
def test_single_completed_outcome_still_answers(route):
    turn, emitted = unstaged(route, completed())
    response, batch = turn.finish('fusion', idle=True)
    assert not batch and response.choices[0].message.content == 'partial'
    assert emitted == [('content', 'partial')]


@pytest.mark.parametrize('route', UNSTAGED)
def test_unstaged_tool_requests_are_still_handed_back(route):
    request = {'toolCallId': 'call-1', 'name': 'read_file', 'arguments': {'path': 'a.txt'}}
    turn, _ = unstaged(route,
                       event('assistant.message', content='', messageId='t1', toolRequests=[request]),
                       event('external_tool.requested', requestId='r1', toolCallId='call-1',
                             toolName='read_file', arguments={'path': 'a.txt'}, hasHandler=False),
                       names={'read_file'})
    response, batch = turn.finish('fusion', idle=False)
    assert [r.name for r in batch] == ['read_file'] and response.choices[0].finish_reason == 'tool_calls'
