"""Offline notice tests using SDK 2.0.9 wire keys and the Fusion trace fixtures."""

import pytest

from copilot_sdk.notices import FusionNotices


@pytest.fixture
def tracker():
    rows = []
    notices = FusionNotices(
        {'gpt-6.1-sol': 'GPT-6.1 Sol', 'gpt-6-luna': 'GPT-6 Luna',
         'claude-opus-5.5': 'Claude Opus 5.5'},
        rows.append,
    )
    return notices.observe, rows


def resolved(pattern='single', phase_plan=None):
    return dict(fusionId='fusion-1', turnId='fusion-1:turn', pattern=pattern,
                policy='standard', syntheticModel='hydrafusion', contractVersion=1,
                primaryModel='gpt-6.1-sol', secondaryModel=None,
                fallbackModel='claude-opus-5.5', followUpModel='gpt-6.1-sol',
                phasePlan=phase_plan or [], hint='PRIVATE_ROUTE_HINT')


def phase(phase_id, kind, role, model, scope):
    return dict(fusionId='fusion-1', phaseId=phase_id, phaseKind=kind,
                role=role, model=model, conversationScope=scope)


def completion(start, duration_ms, **extra):
    return dict(start, durationMs=duration_ms, status='succeeded', verdict=None,
                usage=dict(inputTokens=10, outputTokens=5, requestCount=1), **extra)


@pytest.mark.parametrize('source', ['auto', 'fusion', 'both'])
def test_single_route_publishes_once(tracker, source):
    observe, rows = tracker
    auto = dict(chosenModel='gpt-6.1-sol', autoTier='hydrafusion',
                selectionReason='PRIVATE_SELECTION_REASON')
    if source in {'fusion', 'both'}:
        observe('session.fusion_resolved', resolved())
        assert rows == ['Fusion used GPT-6.1 Sol']
        observe('session.fusion_resolved', resolved())
    if source in {'auto', 'both'}:
        observe('session.auto_mode_resolved', auto.copy())
        assert rows == ['Fusion used GPT-6.1 Sol']
        observe('session.auto_mode_resolved', auto.copy())
    assert rows == ['Fusion used GPT-6.1 Sol']


@pytest.mark.parametrize(('pattern', 'draft_kind', 'review_kind', 'review_role'), [
    ('cascade', 'primary', 'judge', 'judge'),
    ('critique', 'draft', 'critic', 'critic'),
])
def test_staged_notices_only_publish_on_terminal_events(
    tracker, pattern, draft_kind, review_kind, review_role,
):
    observe, rows = tracker
    draft = phase('phase-draft', draft_kind, 'solver', 'gpt-6.1-sol', 'root')
    review = phase('phase-review', review_kind, review_role, 'gpt-6-luna', 'review')
    plan = [dict(kind=p['phaseKind'], role=p['role'], scope=p['conversationScope'],
                 conditional=False) for p in (draft, review)]
    observe('session.fusion_resolved', resolved(pattern, plan))
    observe('assistant.fusion_phase_started', dict(draft, pattern=pattern))
    observe('assistant.message', dict(messageId='draft-1', content='PRIVATE_DRAFT_TEXT'))
    assert rows == []

    done = completion(draft, 11_000.0, content='PRIVATE_PHASE_CONTENT',
                      projectionMessage={'role': 'assistant', 'content': 'PRIVATE_PROJECTION'})
    observe('assistant.fusion_phase_completed', done)
    assert rows == ['Fusion drafted with GPT-6.1 Sol · 11s']

    observe('assistant.fusion_phase_started', dict(review, pattern=pattern))
    observe('assistant.reasoning_delta', dict(reasoningId='review-1',
                                             deltaContent='PRIVATE_REVIEW_REASONING'))
    assert rows == ['Fusion drafted with GPT-6.1 Sol · 11s']

    # An incomplete terminal payload must recover attribution from the start.
    done = completion(review, 4_000.0, content='PRIVATE_REVIEW_TEXT')
    for field in ('model', 'role', 'phaseKind'):
        del done[field]
    observe('assistant.fusion_phase_completed', done)
    assert rows == [
        'Fusion drafted with GPT-6.1 Sol · 11s',
        'Fusion reviewed the draft with GPT-6 Luna · 4s',
    ]


def test_phase_failure_uses_start_metadata_without_exposing_provider_details(tracker):
    observe, rows = tracker
    review = phase('phase-review', 'judge', 'judge', 'gpt-6-luna', 'review')
    observe('assistant.fusion_phase_started', dict(review, pattern='cascade'))
    assert rows == []

    failed = dict(fusionId='fusion-1', phaseId='phase-review', conversationScope='review',
                  status='failed', durationMs=4_000.0, reason='PRIVATE_PHASE_REASON',
                  errorMessage='PRIVATE_PHASE_ERROR')
    observe('assistant.fusion_phase_failed', failed)
    observe('assistant.fusion_phase_failed', failed.copy())
    row, = rows
    assert 'fail' in row.lower()
    assert 'GPT-6 Luna' in row
    assert 'PRIVATE_PHASE_REASON' not in row
    assert 'PRIVATE_PHASE_ERROR' not in row


def test_route_failure_publishes_only_fallback_model(tracker):
    observe, rows = tracker
    route = dict(attemptId='fusion-1:route', policy='standard', syntheticModel='hydrafusion')
    observe('session.fusion_route_started', dict(route, turnKind='user'))
    assert rows == []

    failed = dict(route, fallbackModel='claude-opus-5.5', reason='router_timeout',
                  errorMessage='PRIVATE_ROUTE_ERROR')
    observe('session.fusion_route_failed', failed)
    observe('session.fusion_route_failed', failed.copy())
    assert rows == ['Fusion fell back to Claude Opus 5.5']


def test_phase_dedupe_is_by_phase_id_not_rendered_row(tracker):
    observe, rows = tracker
    for phase_id in ('critic-1', 'critic-2'):
        start = phase(phase_id, 'critic', 'critic', 'gpt-6-luna', 'review')
        observe('assistant.fusion_phase_started', dict(start, pattern='critique'))
        done = completion(start, 4_000.0, content='PRIVATE_REVIEW_TEXT')
        observe('assistant.fusion_phase_completed', done)
        observe('assistant.fusion_phase_completed', dict(done, durationMs=5_000.0))
    assert rows == ['Fusion reviewed the draft with GPT-6 Luna · 4s'] * 2


def test_child_events_do_not_publish_or_consume_root_phase_id(tracker):
    observe, rows = tracker
    draft = phase('phase-draft', 'primary', 'solver', 'gpt-6.1-sol', 'root')
    observe('assistant.fusion_phase_started', dict(draft, pattern='cascade'))
    child = dict(draft, model='claude-opus-5.5')
    # agentId is on the SDK envelope; this two-argument seam receives it in data.
    observe('assistant.fusion_phase_started', dict(child, pattern='cascade', agentId='child-1'))
    observe('assistant.fusion_phase_completed', completion(child, 4_000.0, agentId='child-1'))
    assert rows == []

    done = completion(draft, 11_000.0)
    del done['model']
    observe('assistant.fusion_phase_completed', done)
    assert rows == ['Fusion drafted with GPT-6.1 Sol · 11s']
