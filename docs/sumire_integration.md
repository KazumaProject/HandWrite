# Sumire Keyboard（Full / Lite / F-Droid）組み込みリファレンス

本ドキュメントは `HandWrite` リポジトリ側で管理する組み込み手順書です。
Sumire Keyboard の既存 `sumire_glide`（`app/src/main/cpp/glide/`）および `gemma/handwriting/` の構造に完全準拠しています。

## 1. Native C++（`libsumire_handwrite.so`）の配置

`HandWrite/runtime/cpp/` から以下の 5 ファイルを Sumire の `app/src/main/cpp/handwrite/` へコピーします：
- `sumire_handwrite.hpp`
- `features.cpp`
- `shw_model.cpp`
- `ctc_decoder.cpp`
- `jni_bridge.cpp`

`app/src/main/cpp/CMakeLists.txt` へ `sumire_glide` と同じ再現ビルド設定で追加します：

```cmake
add_library(sumire_handwrite SHARED
    handwrite/features.cpp
    handwrite/shw_model.cpp
    handwrite/ctc_decoder.cpp
    handwrite/jni_bridge.cpp
)
target_include_directories(sumire_handwrite PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/handwrite)
target_compile_options(sumire_handwrite PRIVATE
    -fno-fast-math
    "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
    "$<$<NOT:$<CONFIG:Debug>>:-fdebug-compilation-dir=.>"
    "$<$<NOT:$<CONFIG:Debug>>:-fdebug-prefix-map=${CMAKE_ANDROID_NDK}=/ndk>"
)
target_link_options(sumire_handwrite PRIVATE -Wl,--build-id=sha1)
if(log-lib)
    target_link_libraries(sumire_handwrite PRIVATE ${log-lib})
endif()
```

## 2. モデルアセットの配置と Gradle 設定

- 学習済み INT8 モデルを `app/src/main/assets/handwriting/sumire_handwrite_v1.shw` に配置（約 2.3MB / `tcn_mhsa` なら約 1.9MB）。
- `app/build.gradle`:
  - `androidResources { noCompress += [..., 'shw'] }` に `'shw'` を追加。
  - `lite` フレーバーの `jniLibs.excludes` には **`libsumire_handwrite.so` を含めない**（`libsumire_glide.so` と同様に `full` / `lite` / `liteFdroid` 全フレーバーへ同梱）。

## 3. Kotlin JNI ラッパー（`NativeHandwritingEngine.kt`）

`RomajiGlideNativeEngine.kt` と同じ遅延ロード・スレッドセーフ設計で `HandwritingPoint(x, y)` をそのまま渡します（`HandwritingCanvasView` がすでに高さ=1.0 正規化済みのため座標変換は不要です）。

```kotlin
package com.kazumaproject.markdownhelperkeyboard.handwriting

import android.content.Context
import com.kazumaproject.markdownhelperkeyboard.gemma.handwriting.HandwritingStroke

data class HandwritingCandidate(val text: String, val score: Float)

class NativeHandwritingEngine(private val appContext: Context) {
    private val lock = Any()
    @Volatile private var handle: Long = 0L

    fun ensureLoaded(): Boolean {
        if (handle != 0L) return true
        synchronized(lock) {
            if (handle != 0L) return true
            val shwBytes = appContext.assets.open(ASSET_SHW_PATH).use { it.readBytes() }
            val shlmBytes = runCatching {
                appContext.assets.open(ASSET_SHLM_PATH).use { it.readBytes() }
            }.getOrNull()
            handle = nativeCreate(shwBytes, shlmBytes)
            return handle != 0L
        }
    }

    fun recognize(strokes: List<HandwritingStroke>, topK: Int = 8): List<HandwritingCandidate> {
        if (strokes.isEmpty() || !ensureLoaded()) return emptyList()
        val totalPts = strokes.sumOf { it.points.size }
        if (totalPts == 0) return emptyList()
        val packed = FloatArray(totalPts * 3)
        var off = 0
        strokes.forEachIndexed { sid, stroke ->
            stroke.points.forEach { p ->
                packed[off++] = p.x
                packed[off++] = p.y
                packed[off++] = sid.toFloat()
            }
        }
        val rows = synchronized(lock) {
            if (handle == 0L) emptyArray() else nativeRecognize(handle, packed, topK)
        }
        return rows.mapNotNull { row ->
            val tab = row.lastIndexOf('\t')
            if (tab <= 0) null
            else HandwritingCandidate(row.substring(0, tab), row.substring(tab + 1).toFloatOrNull() ?: -100f)
        }
    }

    fun release() = synchronized(lock) {
        if (handle != 0L) {
            nativeDestroy(handle)
            handle = 0L
        }
    }

    private external fun nativeCreate(shwBytes: ByteArray, shlmBytes: ByteArray?): Long
    private external fun nativeDestroy(handle: Long)
    private external fun nativeRecognize(handle: Long, packedPoints: FloatArray, topK: Int): Array<String>

    companion object {
        private const val ASSET_SHW_PATH = "handwriting/sumire_handwrite_v1.shw"
        private const val ASSET_SHLM_PATH = "handwriting/sumire_handwrite_v1.shlm"
        init { System.loadLibrary("sumire_handwrite") }
    }
}
```

## 4. Gboard 型リアルタイム UX のポイント
- `onStrokeCommitted`（`ACTION_UP`）で待機ディレイなし（または 30ms デバウンス）に `Dispatchers.Default` 上で `recognize()` を実行し、候補バーを即座に更新する。
- `onDrawingStarted` で既存候補を消去しない・`showRecognizing()` スピナーを出さないことで、Gboard のようなちらつきのない連続筆記体験を実現できる。
- `IMEService.kt` 等の `handwritingAvailable` 判定を `nativeHandwritingAvailable || gemmaHandwritingAvailable` に広げることで、`lite` / `liteFdroid` でも既存 UI・ショートカットがそのまま動作する。
