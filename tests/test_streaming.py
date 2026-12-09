"""Synthetic event fixtures at the SDK projection and pinned Hermes stream seams."""
import asyncio
from threading import Event

import pytest
from agent.chat_completion_helpers import interruptible_streaming_api_call
from run_agent import AIAgent

from copilot_sdk.profile import profile
from copilot_sdk.turn import Turn
from test_facade import fake, kwargs, message
from test_handback import make_registry, schema


def event(kind, **data):
    return {'type': kind, 'data': data}


def delta(text, *, reasoning=False):
    return event('assistant.reasoning_delta' if reasoning else 'assistant.message_delta', deltaContent=text)


def run(turn, *events):
    for row in events:
        turn.observe(row)


def test_pinned_hermes_stream_assembler(fake):
    fake.events = [delta('thinking', reasoning=True), delta('hello'), delta(' world'), message('hello world!')]
    received = []
    agent = AIAgent(provider='copilot-sdk', model='fixed', api_key='one', base_url='copilot-sdk://runtime',
                    api_mode='chat_completions', enabled_toolsets=[], skip_memory=True,
                    quiet_mode=True, stream_delta_callback=received.append)
    try:
        response = interruptible_streaming_api_call(agent, kwargs())
    finally:
        agent.close()
    choice = response.choices[0]
    assert choice.message.content == ''.join(received) == 'hello world!'
    assert choice.message.reasoning_content == 'thinking'
    assert choice.finish_reason == 'stop'
    assert response.usage.copilot_usage['fusion_pattern'] is None


def test_single_releases_pending_deltas_without_commit():
    turn = Turn(awaiting_route=True)
    emitted = []
    turn.emit = lambda *parts: emitted.append(parts)
    run(turn, delta('thought', reasoning=True), delta('answer'))
    assert not emitted
    run(turn, event('session.fusion_resolved', pattern='single', phasePlan=[], fusionId='turn'))
    assert emitted == [('reasoning_content', 'thought'), ('content', 'answer')]
    run(turn, message('answer'), event('session.fusion_completed', pattern='single', commitId='unused'))
    response, _ = turn.finish('fusion-max', idle=True)
    assert response.choices[0].message.content == 'answer'
    assert len(emitted) == 2


# Single never stages a commit, even with a plan (runtime answer #8); see
# test_fusion_no_answer.test_single_answers_without_a_commit_whatever_its_plan.
@pytest.mark.parametrize('pattern', ['cascade', 'critique'])
@pytest.mark.parametrize('commits', [True, False])
def test_staged_commit_is_only_visible_answer(pattern, commits, caplog):
    turn = Turn(awaiting_route=True)
    emitted = []
    turn.emit = lambda *parts: emitted.append(parts)
    with caplog.at_level('DEBUG', logger='copilot_sdk.output'):
        run(turn, delta('early draft'), event('session.fusion_resolved', pattern=pattern, fusionId='turn',
                                              phasePlan=[{'kind': 'judge', 'scope': 'review'}]),
            delta('private thought', reasoning=True), message('draft'),
            event('assistant.fusion_phase_started', model='solver-model', role='solver', conversationScope='root'),
            event('session.usage_info', currentTokens=123),
            event('assistant.fusion_phase_started', model='review-model', role='judge', conversationScope='review'),
            event('session.usage_info', currentTokens=987), delta('review'), delta('reasoning', reasoning=True),
            event('assistant.usage', accounting={'sourceSessionId': 'root', 'usageId': '1'}, inputTokens=2000),
            event('assistant.usage', accounting={'sourceSessionId': 'review', 'usageId': '2'}, inputTokens=1999),
            event('assistant.fusion_phase_completed', conversationScope='review'))
    assert not emitted
    attrs = {'commitId': 'commit', 'fusionId': 'turn', 'conversationScope': 'root'}
    run(turn, message('intermediate tool preamble', fusion=attrs, messageId='t', toolRequests=[{'toolCallId': 'x'}]),
        event('session.fusion_completed', outcome='completed', fusionId='turn', commitId='commit'))
    if not commits:
        response, pending = turn.finish('fusion', idle=True)
        assert not pending and response.choices[0].message.content == ''
        assert response.choices[0].finish_reason == 'stop'
        assert not emitted
        return
    answer = message('final', fusion=attrs, messageId='m')
    run(turn, answer, answer)
    response, pending = turn.finish('fusion', idle=True)
    assert not pending
    assert emitted == [('content', 'final')]
    assert response.choices[0].message.reasoning_content is None
    assert response.usage.prompt_tokens == 123
    assert response.usage.copilot_usage['inference_input_tokens'] == 3999
    assert response.usage.copilot_usage['model_uses'] == [
        {'model': 'solver-model', 'role': 'solver'}, {'model': 'review-model', 'role': 'judge'}]
    assert 'review-model (judge)' in caplog.text


def test_router_fallback_is_sdk_owned_not_a_second_request(fake):
    fake.events = [event('session.fusion_route_started'),
                   delta('discard me', reasoning=True),
                   event('session.fusion_route_failed', reason='router_timeout', fallbackModel='sdk-selected'),
                   delta('fallback answer'), message('fallback answer')]
    stream = profile.create_client(api_key='one').chat.completions.create(**kwargs('fusion'), stream=True)
    chunks = list(stream)
    assert chunks[0].choices[0].delta.content == 'fallback answer'
    assert chunks[-1].usage.copilot_usage['fusion_pattern'] == 'route_failed'
    assert len(fake.calls) == 1 and fake.calls[0]['model'] == 'fusion'


@pytest.mark.parametrize('streaming', [True, False])
def test_fusion_status_is_never_a_completion_delta(fake, monkeypatch, streaming):
    from copilot_sdk import facade

    rows = []
    monkeypatch.setattr(facade, 'status_sink', lambda model, sid: rows.append)
    completion = event('assistant.fusion_phase_completed', fusionId='f', phaseId='p',
                       phaseKind='draft', model='fixed', durationMs=3000, content='private draft')
    answer = message('only the answer', messageId='answer', fusion={
        'commitId': 'c', 'fusionId': 'f', 'conversationScope': 'root'})
    events = [
        event('session.fusion_resolved', pattern='critique', fusionId='f'),
        dict(completion, agentId='child'), completion, completion,
        answer, event('session.fusion_completed', outcome='completed', fusionId='f', commitId='c'),
    ]

    async def open_session(*args, **kwargs):
        return 'mock-sdk-session'

    async def advance(handle, *, on_event, **kwargs):
        for row in events:
            on_event(row)
        return True

    async def drop_session(*args, **kwargs):
        pass

    for method in (open_session, advance, drop_session):
        monkeypatch.setattr(fake, method.__name__, method, raising=False)
    list_models = fake.list_models

    async def named_catalog(token):
        catalog = await list_models(token)
        catalog['models'][0]['name'] = 'Catalog Model'
        return catalog

    monkeypatch.setattr(fake, 'list_models', named_catalog)
    options = kwargs('fusion')
    options.update(extra_body={'_copilot_sdk': {'session_id': 'fusion-notice'}}, stream=streaming)
    result = profile.create_client(api_key='one').chat.completions.create(**options)
    if streaming:
        first = next(result)
        assert rows == ['Fusion drafted with Catalog Model · 3s']
        assert vars(first.choices[0].delta) == {'content': 'only the answer'}
        chunks = list(result)
        assert len(chunks) == 2  # Finish reason and usage only.
    else:
        assert result.choices[0].message.content == 'only the answer'
        assert result.choices[0].message.reasoning_content is None
    assert rows == ['Fusion drafted with Catalog Model · 3s']


@pytest.mark.parametrize("owner_model,request_model", [
    ("fusion/high", "fusion-high"), ("fusion-high", "fusion/high"),
])
def test_fusion_notice_matches_legacy_and_canonical_owner(monkeypatch, owner_model, request_model):
    from types import SimpleNamespace

    from agent import side_question_lease, subagent_lifecycle
    from copilot_sdk.hermes_status import status_sink
    from gateway import session_policy

    rows = []
    owner = SimpleNamespace(provider="copilot-sdk", session_id="chat", model=owner_model,
                            platform="cli", _print_fn=rows.append,
                            _vprint=lambda text, **_: rows.append(text))
    monkeypatch.setattr(subagent_lifecycle, "get_active_subagent_parent", lambda: owner)
    monkeypatch.setattr(side_question_lease, "is_unattended_turn", lambda _: False)
    monkeypatch.setattr(session_policy, "active_policy", lambda: None)
    publish = status_sink(request_model, "chat")
    assert publish is not None
    publish("Fusion drafted")
    assert rows == ["  Fusion drafted"]
    assert status_sink("fusion-max", "chat") is None
    assert status_sink(request_model, "another-chat") is None


def test_hermes_stream_tools_are_whole_and_normal_close_preserves_pause(fake, monkeypatch):
    args = {'slot': 3}
    declarations = [dict(toolCallId='sdk-call', name='probe', arguments=args)]
    registry, wire = make_registry([
        event('assistant.message', toolRequests=declarations),
        event('external_tool.requested', requestId='sdk-request', toolCallId='sdk-call', toolName='probe',
              arguments=args, hasHandler=False),
    ], [delta('done'), message('done'), event('session.idle')])
    for method in ('open_session', 'advance', 'drop_session', 'save_session', 'attached_sessions', 'prune'):
        monkeypatch.setattr(fake, method, getattr(registry.adapter, method), raising=False)
    agent = AIAgent(provider='copilot-sdk', model='fixed', api_key='one', base_url='copilot-sdk://runtime',
                    api_mode='chat_completions', enabled_toolsets=[], skip_memory=True, quiet_mode=True)
    options = kwargs()
    options.update(tools=[{'type': 'function', 'function': schema('probe')}],
                   extra_body={'_copilot_sdk': {'session_id': 'stream-tools'}})
    try:
        paused = interruptible_streaming_api_call(agent, options).choices[0]
        assert paused.finish_reason == 'tool_calls'
        call, = paused.message.tool_calls
        assert call.function.arguments == '{"slot":3}'
        assert wire.calls[0][1]['events'] == {'streaming': True}
        assistant = {'role': 'assistant', 'tool_calls': [{'id': call.id, 'type': 'function', 'function': {
            'name': call.function.name, 'arguments': call.function.arguments}}]}
        options['messages'] = [*options['messages'], assistant,
                               {'role': 'tool', 'tool_call_id': call.id, 'content': 'ok'}]
        final = interruptible_streaming_api_call(agent, options).choices[0]
        assert final.message.content == 'done'
        assert [r['requestId'] for r in wire.replies] == ['sdk-request']
        assert not any(method == 'abort' for method, _ in wire.calls)
    finally:
        agent.close()


def test_close_cancels_only_its_stream_ticket(fake, monkeypatch):
    cancelled = Event()

    async def slow(token, *, on_event, **kw):
        on_event(delta('partial'))
        try:
            await asyncio.sleep(60)
        finally:
            cancelled.set()

    normal = fake.turn
    monkeypatch.setattr(fake, 'turn', slow)
    client = profile.create_client(api_key='one')
    first = client.chat.completions.create(**kwargs(), stream=True)
    assert next(first).choices[0].delta.content == 'partial'
    first.close()
    assert cancelled.wait(2)
    assert list(first) == []
    monkeypatch.setattr(fake, 'turn', normal)
    fake.events = [delta('new'), message('new')]
    second = client.chat.completions.create(**kwargs(), stream=True)
    first.close()
    assert next(second).choices[0].delta.content == 'new'
    assert list(second)[-1].usage is not None


def test_hermes_interrupt_aborts_stream_and_rebuilds(fake, monkeypatch):
    registry, wire = make_registry([delta('partial')],
                                   [delta('fresh'), message('fresh'), event('session.idle')])
    aborted = Event()

    async def drop(handle, *, abort):
        await registry.adapter.drop_session(handle, abort=abort)
        if abort:
            aborted.set()

    for method in ('open_session', 'advance', 'save_session', 'attached_sessions', 'prune'):
        monkeypatch.setattr(fake, method, getattr(registry.adapter, method), raising=False)
    monkeypatch.setattr(fake, 'drop_session', drop, raising=False)

    def stop_after_delta(text):
        assert text == 'partial'
        agent.interrupt(hard_cancel=True)

    agent = AIAgent(provider='copilot-sdk', model='fixed', api_key='one', base_url='copilot-sdk://runtime',
                    api_mode='chat_completions', enabled_toolsets=[], skip_memory=True, quiet_mode=True,
                    stream_delta_callback=stop_after_delta)
    options = kwargs()
    options['extra_body'] = {'_copilot_sdk': {'session_id': 'stop-stream'}}
    try:
        with pytest.raises(InterruptedError):
            interruptible_streaming_api_call(agent, options)
        assert aborted.wait(2)
        client = profile.create_client(api_key='one')
        options['messages'] = [{'role': 'user', 'content': 'fresh prompt'}]
        stream = client.chat.completions.create(**options, stream=True)
        assert next(stream).choices[0].delta.content == 'fresh'
        assert list(stream)[-1].usage is not None
        creates = [data['session_id'] for method, data in wire.calls if method == 'create']
        assert len(set(creates)) == 2
        assert ('abort', creates[0]) in wire.calls
    finally:
        agent.close()


def test_close_after_finish_chunk_preserves_pause(fake, monkeypatch):
    """A consumer may stop at the finish_reason chunk and close: the response is known, so keep the pause."""
    args = {'slot': 4}
    declarations = [dict(toolCallId='sdk-call', name='probe', arguments=args)]
    registry, wire = make_registry([
        event('assistant.message', toolRequests=declarations),
        event('external_tool.requested', requestId='sdk-request', toolCallId='sdk-call', toolName='probe',
              arguments=args, hasHandler=False),
    ], [delta('done'), message('done'), event('session.idle')])
    for method in ('open_session', 'advance', 'drop_session', 'save_session', 'attached_sessions', 'prune'):
        monkeypatch.setattr(fake, method, getattr(registry.adapter, method), raising=False)
    client = profile.create_client(api_key='one')
    options = kwargs()
    options.update(tools=[{'type': 'function', 'function': schema('probe')}],
                   extra_body={'_copilot_sdk': {'session_id': 'stream-close-at-finish'}})
    stream = client.chat.completions.create(**options, stream=True)
    calls = None
    for chunk in stream:
        choice, = chunk.choices
        calls = choice.delta.tool_calls if getattr(choice.delta, 'tool_calls', None) else calls
        if choice.finish_reason:
            assert choice.finish_reason == 'tool_calls'
            break
    stream.close()  # e.g. a consumer that breaks on finish_reason, or a generator close
    assert client._paused is stream.ticket and not stream.ticket.cancelled.is_set()
    call, = calls
    assistant = {'role': 'assistant', 'tool_calls': [{'id': call.id, 'type': 'function', 'function': {
        'name': call.function.name, 'arguments': call.function.arguments}}]}
    options['messages'] = [*options['messages'], assistant, {'role': 'tool', 'tool_call_id': call.id, 'content': 'ok'}]
    final = client.chat.completions.create(**options, stream=True)
    assert ''.join(getattr(c.choices[0].delta, 'content', None) or '' for c in final if c.choices) == 'done'
    # The live pause took the results: no abort, no second session.
    assert [r['requestId'] for r in wire.replies] == ['sdk-request']
    assert not any(method == 'abort' for method, _ in wire.calls)
    assert len([1 for method, _ in wire.calls if method == 'create']) == 1


def test_close_after_tool_calls_chunk_preserves_pause(fake, monkeypatch):
    """Stopping right after the tool_calls chunk is also after the response is known."""
    args = {'slot': 5}
    declarations = [dict(toolCallId='sdk-call', name='probe', arguments=args)]
    registry, wire = make_registry([
        event('assistant.message', toolRequests=declarations),
        event('external_tool.requested', requestId='sdk-request', toolCallId='sdk-call', toolName='probe',
              arguments=args, hasHandler=False),
    ], [delta('done'), message('done'), event('session.idle')])
    for method in ('open_session', 'advance', 'drop_session', 'save_session', 'attached_sessions', 'prune'):
        monkeypatch.setattr(fake, method, getattr(registry.adapter, method), raising=False)
    client = profile.create_client(api_key='one')
    options = kwargs()
    options.update(tools=[{'type': 'function', 'function': schema('probe')}],
                   extra_body={'_copilot_sdk': {'session_id': 'stream-close-at-tools'}})
    stream = client.chat.completions.create(**options, stream=True)
    for chunk in stream:
        if chunk.choices and getattr(chunk.choices[0].delta, 'tool_calls', None):
            break
    stream.close()
    assert client._paused is stream.ticket and not stream.ticket.cancelled.is_set()
    assert list(stream) == []  # closed by the consumer: the remaining tail is dropped
    assert not any(method == 'abort' for method, _ in wire.calls)
