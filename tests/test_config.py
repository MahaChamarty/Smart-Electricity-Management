"""Tests for Pydantic configuration loading and validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from emgmt.config import LoadEntry, SplitConfig, load_app_config


def test_load_app_configs_and_registry_rules() -> None:
    cfg = load_app_config(Path("config"))
    assert cfg.settings.bin_minutes == 15
    assert cfg.settings.random_seed == 42
    assert cfg.settings.mqtt.port == 1883
    assert cfg.tariff.power_factor_assumption == pytest.approx(0.90)
    assert len(cfg.registry.loads) >= 1
    for entry in cfg.registry.loads:
        if entry.load_class == "plug":
            assert entry.auto_control_allowed is False


def test_split_must_sum_to_one() -> None:
    with pytest.raises(ValidationError):
        SplitConfig(train=0.6, val=0.2, test=0.1)


@pytest.mark.parametrize(
    ("zone", "load", "load_class"),
    [
        ("server_room", "ac_1", "ac"),
        ("floor_2", "lab_bench_1", "plug"),
        ("wing_a", "medical_fridge", "plug"),
        ("core", "lift_bank_a", "lift"),
        ("stairwell", "emergency_lights", "lighting"),
    ],
)
def test_restricted_loads_cannot_enable_auto_control(
    zone: str, load: str, load_class: str
) -> None:
    with pytest.raises(ValidationError):
        LoadEntry(
            building="B1",
            floor="F1",
            zone=zone,
            load=load,
            **{"class": load_class},
            rated_power_w=1000.0,
            auto_control_allowed=True,
        )
