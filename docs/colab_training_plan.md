# Google Colab 本学習設計書（Sumire HandWrite V2）

Google Colab（Free T4 / Pro L4 / Pro+ A100）で、**切断耐性（Google Drive キャッシュ＋自動レジューム）**・**厳格な未知話者評価（17 学習書体 vs 2 未知評価書体）**・**C++17 実バイナリ検証**まで一気通貫で完了させる本学習設計です。

---

## 1. 全体パイプラインと Google Drive 永続化設計

Colab は一定時間でランタイムがリセットされるため、**再計算コストの高い資産をすべて Google Drive（`/content/drive/MyDrive/SumireHandWrite/`）へ永続化**し、学習開始時に高速なローカル SSD（`/content/`）へコピーして読み込みます。

```mermaid
flowchart TD
    Drive["Google Drive 永続領域<br/>MyDrive/SumireHandWrite/"]
    subgraph Once["初回のみ生成 (再接続時は自動スキップ)"]
        Base["base_strokes_v1.json (7.4 MB)<br/>GlyphWiki + かな/ASCII 3,355字"]
        TrainF["aligned_fonts/ (17 学習書体)<br/>~56,000 原型 · T4/L4 で約 6〜12 分"]
        EvalF["eval_heldout_fonts/ (2 未知評価書体)<br/>zen_kurenaido + yusei_magic · 約 1.5 分"]
    end
    subgraph TrainLoop["切断耐性あり学習ループ (--resume auto)"]
        T["training.train<br/>毎エポック latest.pt (opt/sched 込み) + best.pt を Drive 保存"]
    end
    subgraph Release["自動エクスポート & C++17 品質ゲート"]
        Exp["export_shw.py -> sumire_handwrite_v2.shw (~1.9〜2.9 MB)<br/>build_shlm.py -> sumire_handwrite_v2.shlm (~0.1〜0.4 MB)"]
        Cpp["Colab Linux 上で runtime/cpp ビルド<br/>evaluate.py で未知 2 書体の精度・CER・レイテンシ自動計測"]
    end

    Base --> Drive
    TrainF --> Drive
    EvalF --> Drive
    Drive -->|"高速ローカルコピー"| TrainLoop
    TrainLoop -->|"毎エポック保存"| Drive
    TrainLoop --> Exp --> Cpp --> Drive
```

### 厳格なデータ分割（ゼロリーク保証）
- **学習用バンク（18 系統）**: `canonical_base` ＋ **SIL OFL 17 書体**（`klee_one`, `yomogi`, `hachi_maru_pop`, `yuji_syuku`, `yuji_mai`, `yuji_boku`, `mochiy_pop_one`, `potta_one`, `kiwi_maru`, `kaisei_harunoumi`, `kaisei_opti`, `kaisei_decol`, `hina_mincho`, `shippori_mincho`, `zen_maru_gothic`, `biz_udp_gothic`, `sawarabi_gothic`）
- **厳格な未知評価用バンク（2 書体・学習一切未使用）**: `zen_kurenaido`（ボールペン手書き）、`yusei_magic`（油性マジック手書き）
- `stroke_aligner.py` の `--exclude-font-ids zen_kurenaido yusei_magic` により、物理的に別ディレクトリへ分離します。

---

## 2. GPU ティア別 最適ハイパーパラメータ & 所要時間見積もり

[notebooks/colab_train.ipynb](../notebooks/colab_train.ipynb) が接続先 GPU を自動判別し、以下のプリセットを自動選択します。

| Colab GPU | 精度 (AMP) | `batch_size` | `samples/ep` | `epochs` | 総学習サンプル数 | 整列時間 (初回) | 学習時間目安 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Free T4 (15GB)** | FP16 | 128 | 80,000 | 40 | **320 万** | 約 12〜15 分 | 約 2.5〜3.5 時間（切断時は再実行で自動再開） |
| **Pro L4 (24GB)** | BF16 | 192 | 120,000 | 45 | **540 万** | 約 6〜8 分 | 約 1.5〜2.0 時間 |
| **Pro+ A100 (40/80GB)** | BF16 | 256 | 160,000 | 50 | **800 万** | 約 3〜4 分 | 約 45〜60 分 |

---

## 3. V2 で反映済みの精度向上ポイント（M2 V1 エラー分析由来）

| 課題（M2 V1 評価で検出） | V2 コードでの解決策 |
| :--- | :--- |
| 濁点・半濁点の極小画が `stride=2` で潰れる | `min_pts=3`（Python & C++ 同期済み）＋かなへの微細画ドロップ禁止 |
| 大幅な書き順入替で漢字精度が低下（30.8%） | `--hard-ratio 0.25` で学習サンプルの 25% に強めの隣接/非隣接/部首ブロック入替・逆筆を適用 |
| 連続認識の「惜しい 1 文字ズレ」（正解は Top-2〜5） | 量子化 Char-Bigram LM **`SHLM`** を C++17 CTC Prefix Beam Search へ統合（1 文字目の重みは `0.05×` に抑え単文字難読漢字への悪影響を防止） |
| 4 書体のみによる未知話者ギャップ | **17 書体**の微分可能ベジェ整列原型＋書体間スタイル連続補間 |

---

## 4. 実験比較プラン（推奨 2 本立て）

1. **モデル A（Sumire Lite 最軽量本命）**: `tcn_mhsa`, `hidden_dim=192`, `tcn_layers=4`, `global_layers=2`
   - INT8 サイズ: **約 1.86 MB**（＋ `SHLM` 0.1〜0.4 MB）
   - 推論速度: 単文字 3〜7 ms / 重ね書き ~10 ms / 横書き連続 ~17 ms
2. **モデル B（高精度バランス版・余裕があれば比較）**: `tcn_mhsa`, `hidden_dim=256`, `tcn_layers=4`, `global_layers=3`
   - INT8 サイズ: **約 2.95 MB**（依然 3 MB 未満で Sumire Lite 許容範囲）
   - 3,065 漢字と 5 文字重ね書きの表現力を一段引き上げ
3. **モデル C（任意比較）**: `tcn_bigru`, `hidden_dim=192`（約 2.29 MB）で `tcn_mhsa` と未知 2 書体 CER を直接比較

---

## 5. リリース判定の品質ゲート（Colab 最終セルで自動検証）

Colab の最終セルで `runtime/cpp` を Linux 上でビルドし、エクスポートした `.shw` + `.shlm` をそのまま C++17 エンジンで評価して以下の基準を確認します。

| 評価指標（未知 2 書体・C++17 INT8 実測） | M2 初回 (4書体・40分・LMなし) | Colab V2 目標リリース基準 |
| :--- | :---: | :---: |
| `.shw` + `.shlm` 合計サイズ | 1.86 MB | **≤ 3.5 MB** |
| 単文字 ひらがな / 英数字 Top-5 | 97.5% / 96.7% | **≥ 98.0%** |
| 単文字 JIS第1水準＋常用漢字 Top-1 / Top-5 | 75.0% / 91.2% | **≥ 90.0% / ≥ 97.0%** |
| 横書き連続 IME フレーズ CER / Exact-1 | 8.49% / 69.2% | **≤ 4.0% / ≥ 85.0%** |
| 重ね書き連続 CER / Exact-1 | 17.00% / 68.3% | **≤ 7.0% / ≥ 82.0%** |
| 書き順大幅シャッフル漢字 Top-1 / Top-5 | 30.8% / 56.7% | **≥ 70.0% / ≥ 88.0%** |
