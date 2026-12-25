(function () {
  "use strict";

  var SUPPORTED_LOCALES = ["en", "es", "zh-Hans", "hi", "ar", "pt", "fr", "ja", "ko", "de"];
  var LOCALE_LABELS = {
    "en": "English",
    "es": "Español",
    "zh-Hans": "简体中文",
    "hi": "हिन्दी",
    "ar": "العربية",
    "pt": "Português",
    "fr": "Français",
    "ja": "日本語",
    "ko": "한국어",
    "de": "Deutsch"
  };

  var I18N = {
    "en": {
      skip_to_main: "Skip to content",
      menu_label: "Menu",
      nav_home: "Overview",
      nav_capabilities: "Runners & VRAM",
      nav_tools: "MCP Tools",
      nav_cli: "CLI & Hosts",
      nav_github: "GitHub",
      lang_label: "Language"
    },
    "es": {
      skip_to_main: "Saltar al contenido",
      menu_label: "Menú",
      nav_home: "Resumen",
      nav_capabilities: "Motores y VRAM",
      nav_tools: "Herramientas MCP",
      nav_cli: "CLI y hosts",
      nav_github: "GitHub",
      lang_label: "Idioma"
    },
    "zh-Hans": {
      skip_to_main: "跳至内容",
      menu_label: "菜单",
      nav_home: "概览",
      nav_capabilities: "运行时与显存",
      nav_tools: "MCP 工具",
      nav_cli: "CLI 与宿主",
      nav_github: "GitHub",
      lang_label: "语言"
    },
    "hi": {
      skip_to_main: "सामग्री पर जाएं",
      menu_label: "मेनू",
      nav_home: "सारांश",
      nav_capabilities: "रनर और VRAM",
      nav_tools: "MCP टूल्स",
      nav_cli: "CLI और होस्ट्स",
      nav_github: "GitHub",
      lang_label: "भाषा"
    },
    "ar": {
      skip_to_main: "انتقل إلى المحتوى",
      menu_label: "القائمة",
      nav_home: "نظرة عامة",
      nav_capabilities: "المشغلات وVRAM",
      nav_tools: "أدوات MCP",
      nav_cli: "CLI والمضيفون",
      nav_github: "GitHub",
      lang_label: "اللغة"
    },
    "pt": {
      skip_to_main: "Ir para o conteúdo",
      menu_label: "Menu",
      nav_home: "Visão geral",
      nav_capabilities: "Runners e VRAM",
      nav_tools: "Ferramentas MCP",
      nav_cli: "CLI e Hosts",
      nav_github: "GitHub",
      lang_label: "Idioma"
    },
    "fr": {
      skip_to_main: "Aller au contenu",
      menu_label: "Menu",
      nav_home: "Aperçu",
      nav_capabilities: "Runners et VRAM",
      nav_tools: "Outils MCP",
      nav_cli: "CLI et hôtes",
      nav_github: "GitHub",
      lang_label: "Langue"
    },
    "ja": {
      skip_to_main: "本文へスキップ",
      menu_label: "メニュー",
      nav_home: "概要",
      nav_capabilities: "ランナーとVRAM",
      nav_tools: "MCP ツール",
      nav_cli: "CLI とホスト",
      nav_github: "GitHub",
      lang_label: "言語"
    },
    "ko": {
      skip_to_main: "본문으로 이동",
      menu_label: "메뉴",
      nav_home: "개요",
      nav_capabilities: "러너 및 VRAM",
      nav_tools: "MCP 도구",
      nav_cli: "CLI 및 호스트",
      nav_github: "GitHub",
      lang_label: "언어"
    },
    "de": {
      skip_to_main: "Zum Inhalt springen",
      menu_label: "Menü",
      nav_home: "Überblick",
      nav_capabilities: "Runner & VRAM",
      nav_tools: "MCP-Tools",
      nav_cli: "CLI & Hosts",
      nav_github: "GitHub",
      lang_label: "Sprache"
    }
  };

  function normalizeTag(raw) {
    if (!raw || typeof raw !== "string") return null;
    var trimmed = raw.trim();
    if (!trimmed) return null;
    if (I18N[trimmed]) return trimmed;
    var lower = trimmed.toLowerCase();
    for (var i = 0; i < SUPPORTED_LOCALES.length; i++) {
      if (SUPPORTED_LOCALES[i].toLowerCase() === lower) return SUPPORTED_LOCALES[i];
    }
    try {
      if (typeof Intl !== "undefined" && typeof Intl.Locale === "function") {
        var loc = new Intl.Locale(trimmed).maximize();
        if (loc.language === "zh") return "zh-Hans";
        if (I18N[loc.language]) return loc.language;
      }
    } catch (_) {}
    var base = lower.split("-")[0];
    if (base === "zh") return "zh-Hans";
    return I18N[base] ? base : null;
  }

  function detectLocale() {
    try {
      var params = new URLSearchParams(window.location.search || "");
      var q = normalizeTag(params.get("lang"));
      if (q) return q;
    } catch (_) {}
    try {
      var saved = normalizeTag(window.localStorage.getItem("roshi_model_manager_site_lang"));
      if (saved) return saved;
    } catch (_) {}
    var langs = [];
    if (typeof navigator !== "undefined") {
      if (Array.isArray(navigator.languages) && navigator.languages.length) {
        langs = navigator.languages;
      } else if (navigator.language) {
        langs = [navigator.language];
      }
    }
    for (var i = 0; i < langs.length; i++) {
      var match = normalizeTag(langs[i]);
      if (match) return match;
    }
    return "en";
  }

  function applyLocale(tag, persist) {
    var locale = normalizeTag(tag) || "en";
    var dict = I18N[locale] || I18N.en;
    document.documentElement.lang = locale;
    document.documentElement.dir = locale === "ar" ? "rtl" : "ltr";
    var nodes = document.querySelectorAll("[data-i18n]");
    for (var i = 0; i < nodes.length; i++) {
      var key = nodes[i].getAttribute("data-i18n");
      if (key && dict[key]) {
        nodes[i].textContent = dict[key];
      }
    }
    var select = document.getElementById("site-lang-select");
    if (select) {
      if (dict.lang_label) select.setAttribute("aria-label", dict.lang_label);
      if (select.value !== locale) select.value = locale;
    }
    if (persist) {
      try {
        window.localStorage.setItem("roshi_model_manager_site_lang", locale);
      } catch (_) {}
    }
    return locale;
  }

  function initSwitcher() {
    var select = document.getElementById("site-lang-select");
    if (!select) return;
    while (select.firstChild) {
      select.removeChild(select.firstChild);
    }
    for (var i = 0; i < SUPPORTED_LOCALES.length; i++) {
      var code = SUPPORTED_LOCALES[i];
      var opt = document.createElement("option");
      opt.value = code;
      opt.textContent = LOCALE_LABELS[code] || code;
      select.appendChild(opt);
    }
    select.addEventListener("change", function () {
      applyLocale(select.value, true);
    });
  }

  function init() {
    initSwitcher();
    applyLocale(detectLocale(), false);
  }

  window.RoshiModelManagerSiteI18n = {
    SUPPORTED_LOCALES: SUPPORTED_LOCALES,
    I18N: I18N,
    normalizeTag: normalizeTag,
    detectLocale: detectLocale,
    applyLocale: applyLocale
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
