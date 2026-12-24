#ifndef RESTORE_CORE_H
#define RESTORE_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque engine handle. */
typedef struct restore_engine restore_engine;

/*
 * Create a restoration engine.
 * model_dir: directory containing RetinaFace.mnn / ParseNet.mnn / GFPGANv1Clean.mnn.
 * Returns NULL on failure.
 */
restore_engine *restore_engine_create(const char *model_dir);

/* Destroy the engine. */
void restore_engine_destroy(restore_engine *engine);

/*
 * Enhance a single image (BGR, 8-bit, interleaved).
 * Output is upscaled 2x, BGR 8-bit interleaved.
 * On success returns 0 and writes *out_bgr / *out_w / *out_h;
 * the caller must release *out_bgr with restore_free().
 * On failure returns non-zero.
 */
int restore_engine_enhance(restore_engine *engine,
                           const uint8_t *bgr, int w, int h,
                           uint8_t **out_bgr, int *out_w, int *out_h);

/* Free a buffer returned by the engine. */
void restore_free(void *ptr);

/* Version string. */
const char *restore_version(void);

#ifdef __cplusplus
}
#endif

#endif /* RESTORE_CORE_H */
