"""Turn-local Fusion status projection. Never consume phase content or costs."""
import math
import unicodedata

START = 'assistant.fusion_phase_started'
DONE = 'assistant.fusion_phase_completed'
FAILED = 'assistant.fusion_phase_failed'
_VERBS = {
    'primary': 'drafted', 'draft': 'drafted', 'critic': 'reviewed the draft',
    'judge': 'reviewed', 'repair': 'applied fixes', 'revision': 'revised',
}


def _string(value):
    return value if isinstance(value, str) else ''


class FusionNotices:
    def __init__(self, display_names, publish):
        self.display_names = display_names
        self.publish = publish
        self.pattern = None
        self.routing = False
        self.starts = {}
        self.shown = set()

    def _name(self, model):
        label = _string(self.display_names.get(model)) or model
        # UI-only, one line, no terminal control or bidi formatting characters.
        return ' '.join(''.join(c if unicodedata.category(c)[0] != 'C' else ' '
                                for c in label).split())[:100]

    def _row(self, key, text):
        if key not in self.shown:
            self.shown.add(key)
            self.publish(text)

    def observe(self, event_type, data):
        if data.get('agentId') is not None:
            return
        if event_type == 'session.fusion_route_started':
            self.routing = True
        elif event_type == 'session.fusion_resolved':
            self.pattern = data.get('pattern')
            if self.pattern == 'single' and (model := _string(data.get('primaryModel') or data.get('followUpModel'))):
                self._row('single', f'Fusion used {self._name(model)}')
        elif event_type == 'session.auto_mode_resolved':
            if (self.pattern == 'single' or (self.pattern is None and not self.routing)) and (
                model := _string(data.get('chosenModel'))
            ):
                self._row('single', f'Fusion used {self._name(model)}')
        elif event_type == 'session.fusion_route_failed':
            self.pattern = 'route_failed'
            if model := _string(data.get('fallbackModel')):
                self._row('fallback', f'Fusion fell back to {self._name(model)}')
        elif event_type in (START, DONE, FAILED):
            self._phase(event_type, data)

    def _phase(self, event_type, data):
        if self.pattern == 'single':
            return
        phase_id = _string(data.get('phaseId'))
        if not phase_id:
            return  # Can't correlate or safely dedupe an unattributed phase.
        key = (_string(data.get('fusionId')), phase_id)
        if key in self.shown:
            return
        previous = self.starts.get(key, ('', '', '', ''))
        fields = tuple(_string(data.get(field)) or old for field, old in zip(
            ('model', 'phaseKind', 'role', 'conversationScope'), previous,
        ))
        if event_type == START:
            self.starts[key] = fields
            return
        model, kind, role, scope = fields
        if not model:
            return
        self.starts.pop(key, None)
        name = self._name(model)
        duration = data.get('durationMs')
        suffix = (f' · {duration / 1000:.0f}s' if duration >= 1000 else f' · {duration / 1000:.1f}s') if (
            type(duration) in (int, float) and 0 <= duration < 1e9 and math.isfinite(duration)
        ) else ''
        if event_type == FAILED:
            verb = 'was cancelled' if data.get('status') in ('cancelled', 'canceled') else 'failed'
            text = f'Fusion phase {verb} with {name}'
        else:
            verb = ('reviewed the draft' if scope == 'review' and (kind == 'judge' or role == 'judge')
                    else _VERBS.get(kind) or _VERBS.get(role) or 'used')
            text = f'Fusion {verb} with {name}'
        self._row(key, text + suffix)
