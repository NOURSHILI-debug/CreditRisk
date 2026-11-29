from __future__ import annotations

from pathlib import Path

SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / "aws" / "lambda" / "configure_trigger.ps1"
)


def test_configure_trigger_uses_explicit_put_event() -> None:
    script = SCRIPT_PATH.read_text(encoding="utf-8")

    assert "Events = @('s3:ObjectCreated:Put')" in script
    assert "s3:ObjectCreated:*" not in script


def test_configure_trigger_replaces_only_its_own_trigger() -> None:
    script = SCRIPT_PATH.read_text(encoding="utf-8")

    assert "Where-Object { $_.Id -ne $TriggerId }" in script
    assert "Add-Member -Force" in script
    assert "refusing to overwrite" not in script
    assert "WriteAllText($NotificationPath, $NotificationJson)" in script
    assert "--notification-configuration $NotificationUri" in script


def test_configure_trigger_supports_prefix_variants() -> None:
    script = SCRIPT_PATH.read_text(encoding="utf-8")

    assert "[string]$Prefix = 'raw/'" in script
    assert "[pscustomobject]@{ Name = 'prefix'; Value = $Prefix }" in script
    assert "[pscustomobject]@{ Name = 'suffix'; Value = '.json' }" in script
