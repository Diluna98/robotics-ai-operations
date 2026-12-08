from robotics_ai_ops.settings import load_catalog, dataset_entry, Settings
from robotics_ai_ops.api import create_app
import pytest


def test_catalog_resolution(sandbox):
    settings,cat,root=sandbox
    assert dataset_entry(cat,'lab')[0]==root.resolve()
    assert load_catalog(settings.catalog_path)==cat


def test_api_requires_configured_secret(sandbox):
    settings,_,_=sandbox
    from dataclasses import replace
    with pytest.raises(ValueError):
        create_app(replace(settings,api_key="test"))
