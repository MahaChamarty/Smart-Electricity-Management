"""Pydantic configuration schemas and YAML loaders for settings, tariff, and registry."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

RESTRICTED_AUTO_CONTROL_KEYWORDS = (
    "server",
    "network",
    "lab",
    "laboratory",
    "medical",
    "lift",
    "elevator",
    "emergency",
    "fire",
)


class SplitConfig(BaseModel):
    """Chronological train/val/test split fractions."""

    train: float = Field(gt=0.0, lt=1.0)
    val: float = Field(gt=0.0, lt=1.0)
    test: float = Field(gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _validate_sum(self) -> SplitConfig:
        total = self.train + self.val + self.test
        if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"Split fractions must sum to 1.0, got {total}")
        return self


class MqttConfig(BaseModel):
    """MQTT broker connection and scenario metadata."""

    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)
    scenario_id: str = Field(min_length=1)


class StorageConfig(BaseModel):
    """Data directories and SQLite database path."""

    raw_dir: str = Field(min_length=1)
    interim_dir: str = Field(min_length=1)
    processed_dir: str = Field(min_length=1)
    sqlite_path: str = Field(min_length=1)


class StreamConfig(BaseModel):
    """Streaming, reorder buffer, and replay timing configuration."""

    reorder_buffer_bins: int = Field(default=2, ge=0)
    preload_days: int = Field(default=7, ge=0)
    hero_demo_day: str = Field(default="2019-09-20", min_length=10)
    scenario_bin_interval_sec: float = Field(default=1.0, gt=0.0)


class ControlConfig(BaseModel):
    """Control safety, override pause, cooldown, retry, and savings parameters."""

    default_approval_mode: str = Field(default="suggest_only")
    manual_override_pause_minutes: int = Field(default=240, ge=1)
    cooldown_minutes: int = Field(default=30, ge=0)
    command_expiry_minutes: int = Field(default=30, ge=1)
    command_ack_timeout_sec: float = Field(default=2.0, gt=0.0)
    command_max_retries: int = Field(default=3, ge=0, le=10)
    camera_zero_consecutive_bins: int = Field(default=2, ge=1)
    response_delay_bins: int = Field(default=1, ge=0)
    rebound_share: float = Field(default=0.15, ge=0.0, le=1.0)

    @field_validator("default_approval_mode")
    @classmethod
    def _validate_mode(cls, value: str) -> str:
        allowed = {"suggest_only", "auto_after_hours", "auto_allow_listed"}
        if value not in allowed:
            raise ValueError(f"default_approval_mode must be one of {sorted(allowed)}")
        return value


SENSITIVE_AREA_KEYWORDS = (
    "washroom",
    "restroom",
    "toilet",
    "bath",
    "changing",
    "locker",
    "private",
    "medical",
    "clinic",
    "nurse",
)


class OccupancyConfig(BaseModel):
    """Privacy-preserving occupancy & optional camera people-counter config."""

    camera_enabled: bool = False
    opted_in_camera_zones: list[str] = Field(default_factory=list)
    sensitive_zone_keywords: list[str] = Field(
        default_factory=lambda: list(SENSITIVE_AREA_KEYWORDS)
    )
    camera_confidence_threshold: float = Field(default=0.45, ge=0.05, le=1.0)
    camera_smoothing_frames: int = Field(default=5, ge=1, le=60)
    camera_ttl_seconds: float = Field(default=120.0, gt=0.0)
    camera_debounce_bins: int = Field(default=2, ge=1, le=10)

    @field_validator("opted_in_camera_zones")
    @classmethod
    def _reject_sensitive_opt_in(cls, zones: list[str]) -> list[str]:
        for z in zones:
            zl = z.lower()
            for kw in SENSITIVE_AREA_KEYWORDS:
                if kw in zl:
                    raise ValueError(
                        f"Sensitive zone '{z}' matching '{kw}' cannot be opted into camera counting"
                    )
        return zones


class WeatherConfig(BaseModel):
    """Open-Meteo live weather & offline cache settings (separate from model features)."""

    bangkok_lat: float = 13.7384
    bangkok_lon: float = 100.5320
    delhi_lat: float = 28.5459
    delhi_lon: float = 77.2732
    api_timeout_sec: float = Field(default=4.0, gt=0.0)
    bangkok_cache_path: str = "data/raw/weather/bangkok_open_meteo_2018_2019.json"
    delhi_cache_path: str = "data/raw/weather/delhi_open_meteo_iblend.json"


class SettingsConfig(BaseModel):
    """Top-level project settings validated from config/settings.yaml."""

    project_name: str = Field(min_length=1)
    bin_minutes: int = Field(gt=0)
    random_seed: int = Field(ge=0)
    split: SplitConfig
    mqtt: MqttConfig
    storage: StorageConfig
    timezone: str = Field(min_length=1)
    stream: StreamConfig = Field(default_factory=StreamConfig)
    control: ControlConfig = Field(default_factory=ControlConfig)
    occupancy: OccupancyConfig = Field(default_factory=OccupancyConfig)
    weather: WeatherConfig = Field(default_factory=WeatherConfig)


class TimeOfDayRate(BaseModel):
    """Time-of-day tariff window."""

    name: str = Field(min_length=1)
    start_hour: int = Field(ge=0, le=23)
    end_hour: int = Field(ge=0, le=24)
    rate_per_kwh: float = Field(ge=0.0)


class TariffConfig(BaseModel):
    """Tariff configuration validated from config/tariff.yaml."""

    region: str = Field(min_length=1)
    consumer_category: str = Field(min_length=1)
    energy_rate: float = Field(ge=0.0)
    time_of_day_rates: list[TimeOfDayRate] = Field(default_factory=list)
    fixed_charge: float = Field(ge=0.0)
    demand_charge_per_kva: float = Field(ge=0.0)
    power_factor_assumption: float = Field(gt=0.0, le=1.0)


class LoadEntry(BaseModel):
    """Single load metadata entry in config/registry.yaml."""

    model_config = ConfigDict(populate_by_name=True)

    building: str = Field(min_length=1)
    floor: str = Field(min_length=1)
    zone: str = Field(min_length=1)
    load: str = Field(min_length=1)
    load_class: str = Field(alias="class", min_length=1)
    rated_power_w: float = Field(
        ge=0.0,
        validation_alias=AliasChoices("rated_power_w", "rated_power"),
    )
    auto_control_allowed: bool = False

    @field_validator("rated_power_w")
    @classmethod
    def _validate_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("rated_power_w must be finite")
        return value

    @model_validator(mode="after")
    def _enforce_critical_load_safety(self) -> LoadEntry:
        if not self.auto_control_allowed:
            return self
        haystack = f"{self.zone} {self.load} {self.load_class}".lower()
        for keyword in RESTRICTED_AUTO_CONTROL_KEYWORDS:
            if keyword in haystack:
                raise ValueError(
                    f"auto_control_allowed cannot be true for restricted load/zone "
                    f"matching '{keyword}': {self.load} ({self.zone})"
                )
        return self


class RegistryConfig(BaseModel):
    """Building/floor/zone/load registry validated from config/registry.yaml."""

    loads: list[LoadEntry] = Field(default_factory=list)


class AppConfig(BaseModel):
    """Combined validated application configuration."""

    settings: SettingsConfig
    tariff: TariffConfig
    registry: RegistryConfig


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at top level of {path}")
    return data


def load_settings(path: str | Path = Path("config/settings.yaml")) -> SettingsConfig:
    """Load and validate settings.yaml."""
    return SettingsConfig.model_validate(_read_yaml(Path(path)))


def load_tariff(path: str | Path = Path("config/tariff.yaml")) -> TariffConfig:
    """Load and validate tariff.yaml."""
    return TariffConfig.model_validate(_read_yaml(Path(path)))


def load_registry(path: str | Path = Path("config/registry.yaml")) -> RegistryConfig:
    """Load and validate registry.yaml."""
    return RegistryConfig.model_validate(_read_yaml(Path(path)))


def load_app_config(config_dir: str | Path = Path("config")) -> AppConfig:
    """Load and validate settings, tariff, and registry configs from a directory."""
    base = Path(config_dir)
    return AppConfig(
        settings=load_settings(base / "settings.yaml"),
        tariff=load_tariff(base / "tariff.yaml"),
        registry=load_registry(base / "registry.yaml"),
    )
