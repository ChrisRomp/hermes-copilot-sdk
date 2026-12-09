import logging

from copilot_sdk.output import Output


def test_fusion_resolved_pattern_logged_at_info(caplog):
    out = Output(awaiting_route=True)
    with caplog.at_level(logging.INFO, logger='copilot_sdk.output'):
        out.observe({'type': 'session.fusion_resolved',
                     'data': {'fusionId': 'f-1', 'pattern': 'critique',
                              'phasePlan': [{'id': 'a'}, {'id': 'b'}]}}, lambda *a, **k: None)
    recs = [r for r in caplog.records if 'resolved Fusion pattern' in r.getMessage()]
    assert recs and recs[0].levelno == logging.INFO
    assert 'pattern=critique fusion_id=f-1 phases=2' in recs[0].getMessage()
