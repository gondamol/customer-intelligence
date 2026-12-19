"""Engine selection for reading the source workbook (no workbook needed)."""
from __future__ import annotations

import builtins

from customer_intelligence.sources import retail


def test_env_var_forces_engine(monkeypatch):
    monkeypatch.setenv("CI_EXCEL_ENGINE", " OpenPyXL ")
    assert retail.excel_engine() == "openpyxl"


def test_falls_back_to_openpyxl_without_calamine(monkeypatch):
    monkeypatch.delenv("CI_EXCEL_ENGINE", raising=False)
    real_import = builtins.__import__

    def no_calamine(name, *args, **kwargs):
        if name == "python_calamine":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_calamine)
    assert retail.excel_engine() == "openpyxl"


def test_uses_calamine_when_installed(monkeypatch):
    monkeypatch.delenv("CI_EXCEL_ENGINE", raising=False)
    monkeypatch.setitem(__import__("sys").modules, "python_calamine", object())
    assert retail.excel_engine() == "calamine"
