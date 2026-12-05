"""Entry-point manifest for mloda-community-eforms."""

from __future__ import annotations

from mloda.provider import FeatureGroup

from .answers import OpenLotsFeatureGroup, StatedTotalFeatureGroup
from .reader import EformsReader

FEATURE_GROUPS: list[type[FeatureGroup]] = [EformsReader, OpenLotsFeatureGroup, StatedTotalFeatureGroup]
