"""Best-effort Hermes v0.23.2 UI adapter; no sinks means no presentation."""
import logging

from .catalog import is_fusion_tier_model, normalize_model_id
from .redact import describe

log = logging.getLogger(__name__)


def status_sink(model, session_id):
    """Capture the request's UI owner on the Hermes side of the SDK bridge."""
    if not session_id or not is_fusion_tier_model(model):
        return None
    try:
        from agent.credits_tracker import AgentNotice
        from agent.side_question_lease import is_unattended_turn
        from agent.subagent_lifecycle import get_active_subagent_parent
        from gateway.session_policy import active_policy

        agent = get_active_subagent_parent()
        policy = active_policy()
        if (getattr(agent, 'provider', None) != 'copilot-sdk'
                or getattr(agent, 'session_id', None) != session_id
                or normalize_model_id(getattr(agent, 'model', None) or '') != normalize_model_id(model)
                or is_unattended_turn(agent)):
            return None
        classic_cli = (getattr(policy, 'source', None) == getattr(policy, 'platform', None) == 'cli'
                       or (policy is None and getattr(agent, 'platform', None) == 'cli'))
    except Exception as exc:
        log.debug('No compatible Hermes provider status owner (%s)', describe(exc, 500))
        return None

    def publish(row):
        try:
            if (getattr(agent, 'session_id', None) != session_id or getattr(agent, 'suppress_status_output', False)
                    or getattr(agent, '_mute_notification_reply', False)):
                return
            if classic_cli and callable(getattr(agent, '_print_fn', None)):
                agent._vprint(f'  {row}', force=True)
            elif callable(getattr(agent, 'notice_callback', None)):
                agent._emit_notice(AgentNotice(row, kind='ttl', ttl_ms=6000))
        except Exception as exc:
            log.debug('Hermes provider status renderer failed (%s)', describe(exc, 500))

    return publish
