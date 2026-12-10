# Interface translations

English is the source language. `core.install()` runs before windows are imported
and wraps selected PyQt display methods. `tr()` looks up English text in the active
language JSON, trying exact keys, `{}` templates, sentences and known substrings;
unmatched text remains unchanged. English does not need a lookup. User-entered and
subtitle text should not be translated; test this when changing wrappers.

The saved `ui.language` in config takes precedence over the initial `--lang` and
`VSE_LANG`; English is the fallback. Changing the Settings selection relaunches
the application.

To add a language:

1. Copy `es.json` to `i18n/<code>.json`, keeping the English keys unchanged.
2. Translate the values. Preserve `{}` placeholder count and order, literal braces,
   punctuation and formatting. Consult [GLOSSARY.md](GLOSSARY.md) for terminology.
3. Add the code to `SUPPORTED` in `core.py` and add a Settings selector entry.
4. Run `python scripts/check_i18n.py`, `python scripts/check_language.py`, and
   inspect the interface in both languages. The i18n checker audits `es.json`;
   review the new catalog for equivalent keys and placeholders as well.

`check_i18n.py --report` reports findings without a failing status. Its static
scan finds direct literal arguments to wrapped Qt calls and `tr()`, including
f-string templates. Dead keys are candidates only: dynamic text, runtime
composition and substring translation require manual review before removal.
Never translate persisted identifiers; retain legacy mapping in `session.py`.
