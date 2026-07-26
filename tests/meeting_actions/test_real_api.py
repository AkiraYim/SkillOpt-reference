from __future__ import annotations

import os

import pytest

from demos.meeting_actions.service import MeetingActionService


pytestmark = pytest.mark.real_api


@pytest.mark.skipif(
    os.environ.get("SKILLOPT_RUN_REAL_API") != "1",
    reason="set SKILLOPT_RUN_REAL_API=1 to consume the configured API",
)
def test_real_model_preflight():
    result = MeetingActionService().preflight()
    assert result["endpoint_configured"] is True
    assert result["reachable"] is True
    assert result["model_callable"] is True
