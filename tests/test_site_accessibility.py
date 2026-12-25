from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from model_manager_mcp.dashboard import DASHBOARD_HTML
from model_manager_mcp.lan_share import render_lan_signin_gate_html

REPO_ROOT = Path(__file__).resolve().parent.parent
SITE_DIR = REPO_ROOT / "site"
SITE_PAGES = ["index.html", "capabilities.html", "tools.html", "cli.html"]


def test_site_pages_have_skip_links_landmarks_and_i18n_hooks() -> None:
    for name in SITE_PAGES:
        text = (SITE_DIR / name).read_text(encoding="utf-8")
        assert 'href="styles.css"' in text
        assert '<script src="app.js" defer></script>' in text
        assert 'class="skip-link"' in text and 'href="#main"' in text
        assert '<nav class="site-nav" aria-label="Primary">' in text
        assert 'aria-current="page"' in text
        assert '<main id="main" tabindex="-1">' in text
        assert 'id="site-lang-select"' in text
        if "<table" in text:
            assert 'class="table-wrap"' in text


def test_site_css_has_skip_link_focus_overflow_and_mobile_rules() -> None:
    css = (SITE_DIR / "styles.css").read_text(encoding="utf-8")
    assert ".skip-link" in css
    assert ":focus-visible" in css
    assert ".sr-only" in css
    assert ".table-wrap" in css
    assert "max-inline-size: 100%" in css
    assert "overflow-wrap: break-word" in css
    assert "@media (max-width: 640px)" in css


def test_site_app_js_uses_no_innerhtml_and_supports_10_locales() -> None:
    app_js = SITE_DIR / "app.js"
    src = app_js.read_text(encoding="utf-8")
    assert "innerHTML" not in src
    subprocess.run(["node", "--check", str(app_js)], check=True)
    probe = r"""
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync(process.env.APP_JS, "utf8");
const attrs = {};
const nodes = [{
  getAttribute: (k) => (k === "data-i18n" ? "nav_home" : null),
  textContent: ""
}];
const selectEl = {
  value: "en",
  firstChild: null,
  appendChild() {},
  removeChild() {},
  setAttribute() {},
  addEventListener() {}
};
const sandbox = {
  window: { location: { search: process.env.TEST_SEARCH || "" }, localStorage: { getItem: () => null, setItem() {} } },
  navigator: { languages: (process.env.TEST_LANGS || "es-MX,en").split(",") },
  document: {
    readyState: "loading",
    documentElement: attrs,
    addEventListener() {},
    createElement: () => ({ value: "", textContent: "" }),
    getElementById: (id) => (id === "site-lang-select" ? selectEl : null),
    querySelectorAll: () => nodes
  },
  URLSearchParams,
  Intl
};
vm.runInNewContext(code, sandbox);
const api = sandbox.window.RoshiModelManagerSiteI18n;
const detected = api.detectLocale();
const applied = api.applyLocale(detected, false);
console.log(JSON.stringify({ count: api.SUPPORTED_LOCALES.length, locales: api.SUPPORTED_LOCALES, detected, applied, dir: attrs.dir, navHome: nodes[0].textContent }));
"""
    es_out = subprocess.run(
        ["node", "-e", probe],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "APP_JS": str(app_js), "TEST_LANGS": "es-MX,en", "TEST_SEARCH": ""},
    )
    es_data = json.loads(es_out.stdout)
    assert es_data["count"] == 10
    assert es_data["detected"] == "es"
    assert es_data["dir"] == "ltr"
    assert es_data["navHome"] == "Resumen"

    ar_out = subprocess.run(
        ["node", "-e", probe],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "APP_JS": str(app_js), "TEST_LANGS": "en-US", "TEST_SEARCH": "?lang=ar"},
    )
    ar_data = json.loads(ar_out.stdout)
    assert ar_data["detected"] == "ar"
    assert ar_data["dir"] == "rtl"


def test_dashboard_and_pairing_templates_have_landmarks_locale_init_and_valid_scripts() -> None:
    assert 'class="skip-link"' in DASHBOARD_HTML
    assert 'href="#main-content"' in DASHBOARD_HTML
    assert '<main id="main-content" tabindex="-1">' in DASHBOARD_HTML
    assert 'role="dialog" aria-modal="true"' in DASHBOARD_HTML
    assert ":focus-visible" in DASHBOARD_HTML
    assert "syncModelManagerDashboardLocale" in DASHBOARD_HTML

    lan_html = render_lan_signin_gate_html("Roshi's Model Manager", canonical_hostname="roshi.models.local").decode("utf-8")
    assert 'class="skip-link"' in lan_html
    assert '<main id="main-content" tabindex="-1" class="card">' in lan_html
    assert 'role="alert" aria-live="assertive"' in lan_html
    assert ":focus-visible" in lan_html
    assert "syncPairingDocumentLocale" in lan_html
