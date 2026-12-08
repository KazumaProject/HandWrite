#ifdef __ANDROID__
#include <jni.h>
#include "sumire_handwrite.hpp"

#include <string>
#include <vector>

using namespace sumire::handwrite;

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_kazumaproject_markdownhelperkeyboard_handwriting_NativeHandwritingEngine_nativeCreate(
    JNIEnv* env, jobject /*thiz*/, jbyteArray shwBytes, jbyteArray shlmBytes) {
    if (!shwBytes) return 0;
    auto* engine = new HandwriteEngine();
    jbyte* ptr = env->GetByteArrayElements(shwBytes, nullptr);
    jsize len = env->GetArrayLength(shwBytes);
    bool ok = engine->load_model_from_memory(
        reinterpret_cast<const uint8_t*>(ptr), static_cast<size_t>(len));
    env->ReleaseByteArrayElements(shwBytes, ptr, JNI_ABORT);
    if (ok && shlmBytes) {
        jbyte* lmPtr = env->GetByteArrayElements(shlmBytes, nullptr);
        jsize lmLen = env->GetArrayLength(shlmBytes);
        engine->load_lm_from_memory(
            reinterpret_cast<const uint8_t*>(lmPtr), static_cast<size_t>(lmLen));
        env->ReleaseByteArrayElements(shlmBytes, lmPtr, JNI_ABORT);
    }
    if (!ok) {
        delete engine;
        return 0;
    }
    return reinterpret_cast<jlong>(engine);
}

JNIEXPORT void JNICALL
Java_com_kazumaproject_markdownhelperkeyboard_handwriting_NativeHandwritingEngine_nativeDestroy(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
    delete reinterpret_cast<HandwriteEngine*>(handle);
}

// packedPoints: [x0, y0, strokeId0, x1, y1, strokeId1, ...]
// Returns String[] formatted as "text\tscore"
JNIEXPORT jobjectArray JNICALL
Java_com_kazumaproject_markdownhelperkeyboard_handwriting_NativeHandwritingEngine_nativeRecognize(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jfloatArray packedPoints, jint topK) {
    auto* engine = reinterpret_cast<HandwriteEngine*>(handle);
    jclass strCls = env->FindClass("java/lang/String");
    if (!engine || !packedPoints) return env->NewObjectArray(0, strCls, nullptr);

    jfloat* ptr = env->GetFloatArrayElements(packedPoints, nullptr);
    jsize len = env->GetArrayLength(packedPoints);
    int n_pts = len / 3;

    std::vector<StrokePoint> pts(static_cast<size_t>(n_pts));
    for (int i = 0; i < n_pts; ++i) {
        pts[i].x = ptr[i * 3 + 0];
        pts[i].y = ptr[i * 3 + 1];
        pts[i].stroke_id = static_cast<int32_t>(ptr[i * 3 + 2]);
    }
    env->ReleaseFloatArrayElements(packedPoints, ptr, JNI_ABORT);

    auto cands = engine->recognize(pts.data(), n_pts, static_cast<int>(topK));
    jobjectArray arr = env->NewObjectArray(static_cast<jsize>(cands.size()), strCls, nullptr);
    for (size_t i = 0; i < cands.size(); ++i) {
        std::string row = cands[i].text + "\t" + std::to_string(cands[i].score);
        jstring jrow = env->NewStringUTF(row.c_str());
        env->SetObjectArrayElement(arr, static_cast<jsize>(i), jrow);
        env->DeleteLocalRef(jrow);
    }
    return arr;
}

}  // extern "C"
#endif  // __ANDROID__
