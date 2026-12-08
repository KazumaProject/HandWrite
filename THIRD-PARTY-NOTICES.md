# Third-Party Notices

This project uses clean, permissively licensed open data sources compatible with Apache-2.0 distribution.

## GlyphWiki Data
- Source: https://glyphwiki.org/dump.tar.gz
- Usage: Kanji and CJK structural centerline stroke extraction (`data_pipeline/glyphwiki_parser.py`).
- License: GlyphWiki Data License

> These data files are free software.
> Unlimited permission is hereby granted to use, copy, and distribute
> these files, with or without modification, either commercially
> or non-commercially.
>
> THIS DATA IS PROVIDED "AS IS" WITHOUT ANY WARRANTY.
> License of this document is the same as the data files.
>
> Copyright 2009 GlyphWiki Project.

## SIL OFL 1.1 Japanese Fonts (google/fonts)
- Source: https://github.com/google/fonts (`ofl/`)
- Usage: Multi-writer style extraction via differentiable stroke alignment (`data_pipeline/stroke_aligner.py`) and 2D visual teacher quality gate (`data_pipeline/teacher_2d.py`). Font binaries themselves are NOT redistributed in the model or APK.
- Fonts listed in `data_pipeline/font_registry.yaml` (19 families: Klee One, Yomogi, Zen Kurenaido, Yusei Magic, Hachi Maru Pop, Yuji Syuku, Yuji Mai, Yuji Boku, Mochiy Pop One, Potta One, Kiwi Maru, Kaisei HarunoUmi, Kaisei Opti, Kaisei Decol, Hina Mincho, Shippori Mincho, Zen Maru Gothic, BIZ UDPGothic, Sawarabi Gothic).
- License: SIL Open Font License 1.1 (OFL-1.1).

