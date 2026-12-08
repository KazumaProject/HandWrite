# Sumire HandWrite

**Apache-2.0 完全オープンライセンス**で学習パイプライン・推論エンジン・量子化モデル重みまで公開できる、超軽量・リアルタイム（Gboard 型）オンライン日本語手書き文字認識システムです。

**Android / Sumire Keyboard Lite（F-Droid 準拠・完全オフライン・外部 ML ランタイム非依存）** をターゲットに、依存ゼロの純 C++17 + ARM NEON 推論エンジン（`SHW1`）として設計されています。

---

## 主な特徴

- **100% クリーンな OSS ライセンス（Apache-2.0）**
  - 研究限定データセット（ETL / Nakayosi / CASIA 等）や ShareAlike 継承データ（KanjiVG 等）を一切使用しません。
  - **GlyphWiki KAGE データ**（GlyphWiki Data License）＋ **SIL OFL 1.1 日本語手書き書体 19 種**への PyTorch 微分可能ベジェ整列（`StrokeAligner`）＋ **2D 多書体視覚教師品質ゲート** ＋ **仮想ライター運動力学合成**により、単一話者の癖を排除した多様な筆致を自動生成します。
- **3 モード単一モデル対応（Gboard 型の挙動）**
  - **単文字**・**横書き連続文字列**・**重ね書き（オーバーラップ）連続文字列**の 3 モードを 1 つの CTC モデルで統合認識。モード切替 UI は不要です。
- **超軽量・低遅延オンデバイス推論**
  - 対象語彙 **3,356 クラス**（ひらがな・カタカナ・英数字・記号・JIS第1水準漢字 2,965 字・第2水準常用/頻出漢字 100 字・CTC `<BLANK>`）。
  - Per-channel INT8 量子化（`SHW1` バイナリ）：`tcn_bigru` **2.29 MB** / `tcn_mhsa` **1.86 MB**（語彙テーブル込み）。
  - 出力層 INT8 保持演算 ＋ **Blank-Gate 早期スキップ** により省メモリかつ高速推論。
  - PyTorch FP32 vs C++17 ARM NEON INT8 数値一致検証済み（特徴量最大誤差 `< 1.5e-5`、ロジットコサイン類似度 `1.000000`）。

---

## アーキテクチャ

```text
タッチ点列 (x, y, stroke_id)
  └─▶ 10次元オンライン特徴抽出 (features.cpp / training/features.py)
        ・Yスパン正規化 + 弧長等間隔リサンプリング + ペン上げジャンプ明示トークン
  └─▶ Stride-2 Stem Conv1D (10 → 192) + LayerNorm + SiLU
  └─▶ Dilated Depthwise-Separable SwiGLU TCN × 4層 (k=5, d=1,2,4,8)
  └─▶ グローバル双方向エンコーダ (BiGRU 2層 または MHSA+SwiGLU 2層)
  └─▶ Blank-Gate 早期スキップ + INT8 Classifier (192 → 3,356)
  └─▶ CTC Prefix Beam Search (Top-N 候補出力)
```

---

## クイックスタート

### 1. 環境構築（Python 3.10+ / Mac M2 MPS・CUDA・CPU）
```bash
pip install -e ".[dev]"
```

### 2. Phase 0: ボキャブラリ & GlyphWiki ベースストローク構築（全 3,355 字）
```bash
python3 -m vocab.build_vocab
mkdir -p data/raw && curl -L -o data/raw/dump.tar.gz https://glyphwiki.org/dump.tar.gz
tar -xzf data/raw/dump.tar.gz -C data/raw dump_newest_only.txt
python3 -m data_pipeline.build_base_strokes
```

### 3. Phase 1: SIL OFL 1.1 日本語手書き書体 19 種の取得 & 微分可能ベジェ整列
```bash
python3 -m data_pipeline.fetch_fonts
python3 -m data_pipeline.stroke_aligner --batch-size 128 --steps 75
```

### 4. Phase 3: 3 モード統合学習（Google Colab 推奨 / Mac M2 MPS 対応）
Google Colab（T4 / L4 / A100）では [notebooks/colab_train.ipynb](notebooks/colab_train.ipynb) をそのまま実行できます。

ローカル（Mac M2 等）での学習・エクスポート：
```bash
python3 -m training.train --backbone tcn_bigru --epochs 30 --samples-per-epoch 60000
python3 -m training.export_shw --ckpt checkpoints/handwrite_v1/best.pt --out outputs/sumire_handwrite_v1.shw
```

### 5. Phase 4: C++17 NEON 推論エンジンビルド・数値一致テスト・Web デモ
```bash
cmake -S runtime/cpp -B runtime/cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/cpp/build -j4

# Python & C++ 数値一致テスト一式
python3 -m unittest discover -s tests -v

# Gboard 風ローカル試し書きデモ（http://127.0.0.1:8765）
python3 -m runtime.web_demo.server --shw outputs/sumire_handwrite_v1.shw --port 8765
```

Android / Sumire Keyboard（Full / Lite / F-Droid）への組み込み手順は [docs/sumire_integration.md](docs/sumire_integration.md) を参照してください。

---

## ディレクトリ構成

| パス | 役割 |
| :--- | :--- |
| `vocab/` | 3,356 クラス語彙定義（`build_vocab.py`, `vocab_ja_v1.json`） |
| `data_pipeline/` | GlyphWiki KAGE パーサ、教科書準拠かな/ASCII 定義、SIL OFL 書体取得、微分可能ベジェ整列（`stroke_aligner.py`）、2D 視覚教師（`teacher_2d.py`）、仮想ライター＆3モード合成（`writer_synth.py`, `sequence_composer.py`） |
| `training/` | 10次元特徴抽出、SwiGLU TCN + BiGRU/MHSA モデル、CTC Beam Search、学習・評価、`SHW1` INT8 エクスポート |
| `runtime/cpp/` | 依存ゼロ C++17 + ARM NEON 推論ライブラリ（Android JNI / C ABI / 数値一致 CLI） |
| `runtime/web_demo/` | ローカル確認・デモ用 Gboard 風ブラウザ手書き UI |
| `notebooks/` | Google Colab GPU 本学習ノートブック |
| `docs/` | Android / Sumire Keyboard 組み込みリファレンス |
| `tests/` | ボキャブラリ・KAGE・モデル・PyTorch vs C++ 数値一致テスト |

---

## ライセンス

- コードおよび生成モデル重み: **Apache License 2.0**（[LICENSE](LICENSE)）
- 使用データソースのライセンス表記: [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)
