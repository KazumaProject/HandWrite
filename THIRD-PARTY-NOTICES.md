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
- Usage: Direct 2D rendering for V3 visual CRNN training (`data_pipeline/dataset_v3.py`), multi-writer stroke alignment (`data_pipeline/stroke_aligner.py`), and 2D visual teacher (`data_pipeline/teacher_2d.py`). Font binaries themselves are NOT redistributed in the model or APK.
- Fonts listed in `data_pipeline/font_registry.yaml` (44 families under SIL OFL 1.1).
- License: SIL Open Font License 1.1 (OFL-1.1).

## Google Mozc Open-Source Dictionary (`dictionary_oss`)
- Source: https://github.com/google/mozc (`src/data/dictionary_oss/`)
- Usage: Statistical Japanese character bigram extraction for `SHLM` v2 (`training/build_shlm_v2.py`) and modern Japanese word list for multi-character synthetic training. Only quantized statistical character transition probabilities (`.shlm`) are distributed.
- License: BSD 3-Clause License (Copyright Google Inc.).

