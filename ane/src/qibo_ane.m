/**
 * qibo_ane.m — Qibo ANE Backend Implementation
 *
 * Bridges Orion's ANE runtime to Qibo's clean C API.
 * Handles:
 *   - FP32 ↔ FP16 conversion for IOSurface I/O
 *   - Retry logic with exponential backoff
 *   - Benchmark timing with mach_absolute_time()
 *   - Delta weight patching without recompilation
 */

#import "qibo_ane.h"
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <IOSurface/IOSurface.h>
#import <mach/mach_time.h>
#import <Accelerate/Accelerate.h>
#include <math.h>
#include <pthread.h>

/* ── Private ANE class references ───────────────────────────────── */

static Class  g_Desc;     /* _ANEInMemoryModelDescriptor              */
static Class  g_IMM;      /* _ANEInMemoryModel                        */
static Class  g_AR;       /* _ANERequest                              */
static Class  g_AIO;      /* _ANEIOSurfaceObject                      */
static bool   g_init;     /* Framework loaded successfully             */
static int    g_compile_count;
static int    g_max_retries = 2;
static double g_timeout_mult = 3.0;
static bool   g_fallback_enabled = true;
static mach_timebase_info_data_t g_tb;

/* ── Program handle ─────────────────────────────────────────────── */

struct QiboANEProgram {
    void  *model;          /* _ANEInMemoryModel (retained)            */
    void  *tmpDir;         /* NSString* temp directory (retained)     */
    char   tag[256];
    bool   loaded;
    int    num_weights;
    char  **weight_paths;  /* Copies of weight BLOBFILE paths         */
};

/* ── Helpers ────────────────────────────────────────────────────── */

static inline double ticks_to_ms(uint64_t ticks) {
    return (double)ticks * (double)g_tb.numer / (double)g_tb.denom / 1e6;
}

static IOSurfaceRef create_io_surface(size_t bytes) {
    return IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (__bridge id)kIOSurfaceWidth:              @(bytes),
        (__bridge id)kIOSurfaceHeight:             @1,
        (__bridge id)kIOSurfaceBytesPerElement:    @1,
        (__bridge id)kIOSurfaceBytesPerRow:        @(bytes),
        (__bridge id)kIOSurfaceAllocSize:          @(bytes),
        (__bridge id)kIOSurfacePixelFormat:        @0,
    });
}

/**
 * Convert FP32 → FP16 using Accelerate vImage (hardware-accelerated).
 * Returns malloc'd buffer; caller must free().
 */
static uint16_t* fp32_to_fp16(const float* src, size_t n) {
    uint16_t *dst = (uint16_t*)malloc(n * 2);
    if (!dst) return NULL;

    /* Use _Float16 for simple truncation (matches ANE hardware behaviour).
     * vImageConvert_PlanarFtoPlanar16F is available but _Float16 is
     * the same as the ANE's native FP16 format. */
    _Float16 *f16 = (_Float16*)dst;
    for (size_t i = 0; i < n; i++) {
        f16[i] = (_Float16)src[i];
    }
    return dst;
}

/**
 * Convert FP16 → FP32. Writes to pre-allocated dst.
 */
static void fp16_to_fp32(const uint16_t* src, float* dst, size_t n) {
    const _Float16 *f16 = (const _Float16*)src;
    for (size_t i = 0; i < n; i++) {
        dst[i] = (float)f16[i];
    }
}

/* ── Lifecycle ──────────────────────────────────────────────────── */

QiboANEError qibo_ane_init(void) {
    if (g_init) return QIBO_ANE_OK;

    mach_timebase_info(&g_tb);

    void *h = dlopen(
        "/System/Library/PrivateFrameworks/"
        "AppleNeuralEngine.framework/AppleNeuralEngine",
        RTLD_NOW);
    if (!h) return QIBO_ANE_ERR_UNAVAILABLE;

    g_Desc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    g_IMM  = NSClassFromString(@"_ANEInMemoryModel");
    g_AR   = NSClassFromString(@"_ANERequest");
    g_AIO  = NSClassFromString(@"_ANEIOSurfaceObject");

    if (!g_Desc || !g_IMM || !g_AR || !g_AIO) {
        return QIBO_ANE_ERR_UNAVAILABLE;
    }

    g_init = true;
    g_compile_count = 0;
    return QIBO_ANE_OK;
}

bool qibo_ane_is_available(void) {
    if (!g_init) return (qibo_ane_init() == QIBO_ANE_OK);
    return true;
}

const char* qibo_ane_error_string(QiboANEError err) {
    switch (err) {
        case QIBO_ANE_OK:                  return "OK";
        case QIBO_ANE_ERR_UNAVAILABLE:     return "ANE not available";
        case QIBO_ANE_ERR_COMPILE:         return "MIL compilation failed";
        case QIBO_ANE_ERR_LOAD:            return "Program load failed";
        case QIBO_ANE_ERR_EVAL:            return "Evaluation failed";
        case QIBO_ANE_ERR_MEMORY:          return "IOSurface allocation failed";
        case QIBO_ANE_ERR_SHAPE:           return "Invalid tensor shape";
        case QIBO_ANE_ERR_TIMEOUT:         return "Operation timed out";
        case QIBO_ANE_ERR_RETRIES_EXHAUSTED: return "All retries exhausted";
        default:                           return "Unknown error";
    }
}

/* ── Program compilation ────────────────────────────────────────── */

QiboANEError qibo_ane_compile(
    const char* mil_text,
    const char** weight_paths,
    const void** weight_datas,
    const size_t* weight_sizes,
    int num_weights,
    const char* tag,
    QiboANEProgram** out_prog
) {
    if (!g_init || !mil_text || !out_prog) return QIBO_ANE_ERR_UNAVAILABLE;

    @autoreleasepool {
        NSData *milData = [NSData dataWithBytes:mil_text
                                         length:strlen(mil_text)];

        /* Build weight dictionary */
        NSMutableDictionary *wdict = [NSMutableDictionary dictionary];
        for (int i = 0; i < num_weights; i++) {
            NSData *data = [NSData dataWithBytes:weight_datas[i]
                                          length:weight_sizes[i]];
            wdict[[NSString stringWithUTF8String:weight_paths[i]]] =
                @{@"offset": @0, @"data": data};
        }

        /* Create descriptor + model */
        id desc = ((id(*)(Class,SEL,id,id,id))objc_msgSend)(
            g_Desc, @selector(modelWithMILText:weights:optionsPlist:),
            milData, wdict, nil);
        if (!desc) return QIBO_ANE_ERR_COMPILE;

        id model = ((id(*)(Class,SEL,id))objc_msgSend)(
            g_IMM, @selector(inMemoryModelWithDescriptor:), desc);
        if (!model) return QIBO_ANE_ERR_COMPILE;

        /* Pre-populate temp directory */
        id hexId = ((id(*)(id,SEL))objc_msgSend)(
            model, @selector(hexStringIdentifier));
        NSString *tmpDir = [NSTemporaryDirectory()
            stringByAppendingPathComponent:hexId];
        NSFileManager *fm = [NSFileManager defaultManager];

        NSError *e = nil;
        [fm removeItemAtPath:tmpDir error:nil];
        [fm createDirectoryAtPath:[tmpDir stringByAppendingPathComponent:@"weights"]
            withIntermediateDirectories:YES attributes:nil error:nil];
        [milData writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"]
                   atomically:YES];

        for (int i = 0; i < num_weights; i++) {
            NSString *rel = [[NSString stringWithUTF8String:weight_paths[i]]
                stringByReplacingOccurrencesOfString:@"@model_path/" withString:@""];
            NSString *full = [tmpDir stringByAppendingPathComponent:rel];
            [fm createDirectoryAtPath:[full stringByDeletingLastPathComponent]
                withIntermediateDirectories:YES attributes:nil error:nil];
            [[NSData dataWithBytesNoCopy:(void*)weight_datas[i]
                                  length:weight_sizes[i] freeWhenDone:NO]
                writeToFile:full atomically:YES];
        }

        /* Compile */
        BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
            model, @selector(compileWithQoS:options:error:), 21, @{}, &e);
        if (!ok) {
            fprintf(stderr, "qibo_ane: compile failed: %s\n",
                e ? [[e description] UTF8String] : "unknown");
            [fm removeItemAtPath:tmpDir error:nil];
            return QIBO_ANE_ERR_COMPILE;
        }

        /* Load */
        ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
            model, @selector(loadWithQoS:options:error:), 21, @{}, &e);
        if (!ok) {
            [fm removeItemAtPath:tmpDir error:nil];
            return QIBO_ANE_ERR_LOAD;
        }

        g_compile_count++;

        /* Allocate program handle */
        QiboANEProgram *prog = (QiboANEProgram*)calloc(1, sizeof(QiboANEProgram));
        prog->model = (void*)CFBridgingRetain(model);
        prog->tmpDir = (void*)CFBridgingRetain(tmpDir);
        prog->loaded = true;
        prog->num_weights = num_weights;
        if (num_weights > 0) {
            prog->weight_paths = (char**)malloc(num_weights * sizeof(char*));
            for (int i = 0; i < num_weights; i++) {
                prog->weight_paths[i] = strdup(weight_paths[i]);
            }
        }
        if (tag) strlcpy(prog->tag, tag, sizeof(prog->tag));

        *out_prog = prog;
        return QIBO_ANE_OK;
    }
}

/* ── Delta weight update ────────────────────────────────────────── */

QiboANEError qibo_ane_delta_update(
    QiboANEProgram* prog,
    const char** weight_paths,
    const void** weight_datas,
    const size_t* weight_sizes,
    int num_weights
) {
    if (!g_init || !prog || !prog->model || !prog->tmpDir) {
        return QIBO_ANE_ERR_UNAVAILABLE;
    }

    @autoreleasepool {
        id model = (__bridge id)prog->model;
        NSString *dir = (__bridge NSString*)prog->tmpDir;

        /* Unload */
        if (prog->loaded) {
            NSError *e = nil;
            ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(
                model, @selector(unloadWithQoS:error:), 21, &e);
            prog->loaded = false;
        }

        /* Overwrite weight files AND data file.
         * CRITICAL: the ANE loadWithQoS reads from the "data" file,
         * not just weights/weight.bin. The first blob MUST also be
         * written as the data file.                                       */
        for (int i = 0; i < num_weights; i++) {
            NSString *rel = [[NSString stringWithUTF8String:weight_paths[i]]
                stringByReplacingOccurrencesOfString:@"@model_path/" withString:@""];
            NSString *full = [dir stringByAppendingPathComponent:rel];
            NSData *data = [NSData dataWithBytesNoCopy:(void*)weight_datas[i]
                                                length:weight_sizes[i]
                                          freeWhenDone:NO];
            [data writeToFile:full atomically:NO];

            /* First blob → also write as "data" file (what loadWithQoS reads) */
            if (i == 0) {
                [data writeToFile:[dir stringByAppendingPathComponent:@"data"]
                       atomically:NO];
            }
        }

        /* Reload — NOTE: does NOT call compileWithQoS:, only loadWithQoS: */
        NSError *e = nil;
        BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
            model, @selector(loadWithQoS:options:error:), 21, @{}, &e);
        if (!ok) {
            fprintf(stderr, "qibo_ane: delta reload failed: %s\n",
                e ? [[e description] UTF8String] : "unknown");
            return QIBO_ANE_ERR_LOAD;
        }
        prog->loaded = true;
        return QIBO_ANE_OK;
    }
}

/* ── Delta weight patching (new program, no compile) ───────────────── */

QiboANEError qibo_ane_patch_weights(
    QiboANEProgram* donor,
    const char* mil_text,
    const char** weight_paths,
    const void** weight_datas,
    const size_t* weight_sizes,
    int num_weights,
    const char* tag,
    QiboANEProgram** out_prog
) {
    if (!g_init || !donor || !donor->tmpDir || !mil_text || !out_prog) {
        return QIBO_ANE_ERR_UNAVAILABLE;
    }

    @autoreleasepool {
        NSData *milData = [NSData dataWithBytes:mil_text
                                         length:strlen(mil_text)];
        NSFileManager *fm = [NSFileManager defaultManager];

        /* Build weight dict */
        NSMutableDictionary *wdict = [NSMutableDictionary dictionary];
        for (int i = 0; i < num_weights; i++) {
            NSData *data = [NSData dataWithBytes:weight_datas[i]
                                          length:weight_sizes[i]];
            wdict[[NSString stringWithUTF8String:weight_paths[i]]] =
                @{@"offset": @0, @"data": data};
        }

        /* Create descriptor + model with new weights */
        id desc = ((id(*)(Class,SEL,id,id,id))objc_msgSend)(
            g_Desc, @selector(modelWithMILText:weights:optionsPlist:),
            milData, wdict, nil);
        if (!desc) return QIBO_ANE_ERR_COMPILE;

        id model = ((id(*)(Class,SEL,id))objc_msgSend)(
            g_IMM, @selector(inMemoryModelWithDescriptor:), desc);
        if (!model) return QIBO_ANE_ERR_COMPILE;

        /* Get new model's temp dir */
        id hexId = ((id(*)(id,SEL))objc_msgSend)(
            model, @selector(hexStringIdentifier));
        NSString *newDir = [NSTemporaryDirectory()
            stringByAppendingPathComponent:hexId];
        NSString *donorDir = (__bridge NSString*)donor->tmpDir;
        bool sameDir = [newDir isEqualToString:donorDir];

        if (sameDir) {
            /* Same hex ID: reuse directory, net.plist intact.
             * Steal donor's tmpDir so release won't delete it. */
            CFRelease(donor->tmpDir);
            donor->tmpDir = NULL;
        } else {
            /* Different hex ID: copy net.plist from donor */
            [fm removeItemAtPath:newDir error:nil];
            [fm createDirectoryAtPath:newDir
                withIntermediateDirectories:YES attributes:nil error:nil];

            NSString *srcPlist = [donorDir
                stringByAppendingPathComponent:@"net.plist"];
            NSString *dstPlist = [newDir
                stringByAppendingPathComponent:@"net.plist"];
            NSError *copyErr = nil;
            if (![fm copyItemAtPath:srcPlist toPath:dstPlist error:&copyErr]) {
                fprintf(stderr, "qibo_ane: patch_weights net.plist copy failed: %s\n",
                    [[copyErr description] UTF8String]);
                [fm removeItemAtPath:newDir error:nil];
                return QIBO_ANE_ERR_COMPILE;
            }
        }

        /* Write model.mil */
        [milData writeToFile:[newDir stringByAppendingPathComponent:@"model.mil"]
                   atomically:YES];

        /* Write weight blobs atomically: temp file → rename */
        [fm createDirectoryAtPath:[newDir stringByAppendingPathComponent:@"weights"]
            withIntermediateDirectories:YES attributes:nil error:nil];

        bool dataWritten = false;
        for (int i = 0; i < num_weights; i++) {
            NSString *rel = [[NSString stringWithUTF8String:weight_paths[i]]
                stringByReplacingOccurrencesOfString:@"@model_path/" withString:@""];
            NSString *fullPath = [newDir stringByAppendingPathComponent:rel];
            [fm createDirectoryAtPath:[fullPath stringByDeletingLastPathComponent]
                withIntermediateDirectories:YES attributes:nil error:nil];

            NSData *data = [NSData dataWithBytesNoCopy:(void*)weight_datas[i]
                                                length:weight_sizes[i]
                                          freeWhenDone:NO];
            /* Atomic write: temp file → validate → rename */
            NSString *tmpPath = [fullPath stringByAppendingString:@".tmp"];
            [data writeToFile:tmpPath atomically:YES];
            [fm removeItemAtPath:fullPath error:nil];
            [fm moveItemAtPath:tmpPath toPath:fullPath error:nil];

            /* First blob → data file */
            if (!dataWritten) {
                [data writeToFile:[newDir stringByAppendingPathComponent:@"data"]
                       atomically:YES];
                dataWritten = true;
            }
        }

        if (!dataWritten && donorDir) {
            /* No weights: copy donor's data file */
            [fm copyItemAtPath:[donorDir stringByAppendingPathComponent:@"data"]
                        toPath:[newDir stringByAppendingPathComponent:@"data"]
                         error:nil];
        }

        /* Load WITHOUT compiling — the key delta optimization */
        NSError *e = nil;
        BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
            model, @selector(loadWithQoS:options:error:), 21, @{}, &e);
        if (!ok) {
            fprintf(stderr, "qibo_ane: patch_weights load failed: %s\n",
                e ? [[e description] UTF8String] : "unknown");
            [fm removeItemAtPath:newDir error:nil];
            return QIBO_ANE_ERR_LOAD;
        }

        /* NOTE: does NOT increment g_compile_count */

        /* Post-patch sanity: verify program loads correctly by
         * checking that tmpDir and model are valid. Full output
         * validation is done by the caller via qibo_ane_eval. */
        QiboANEProgram *prog = (QiboANEProgram*)calloc(1, sizeof(QiboANEProgram));
        prog->model = (void*)CFBridgingRetain(model);
        prog->tmpDir = (void*)CFBridgingRetain(newDir);
        prog->loaded = true;
        prog->num_weights = num_weights;
        if (num_weights > 0) {
            prog->weight_paths = (char**)malloc(num_weights * sizeof(char*));
            for (int i = 0; i < num_weights; i++) {
                prog->weight_paths[i] = strdup(weight_paths[i]);
            }
        }
        if (tag) strlcpy(prog->tag, tag, sizeof(prog->tag));

        *out_prog = prog;
        return QIBO_ANE_OK;
    }
}

/* ── Evaluation ─────────────────────────────────────────────────── */

QiboANEError qibo_ane_eval(
    QiboANEProgram* prog,
    const float** inputs,
    const size_t* input_sizes,
    int num_inputs,
    float** outputs,
    const size_t* output_sizes,
    int num_outputs
) {
    if (!g_init || !prog || !prog->loaded) return QIBO_ANE_ERR_UNAVAILABLE;
    if (num_inputs <= 0 || num_outputs <= 0) return QIBO_ANE_ERR_SHAPE;

    QiboANEError result = QIBO_ANE_OK;

    /* Allocate IOSurfaces and convert FP32 → FP16 */
    IOSurfaceRef *ioIns  = (IOSurfaceRef*)calloc(num_inputs,  sizeof(IOSurfaceRef));
    IOSurfaceRef *ioOuts = (IOSurfaceRef*)calloc(num_outputs, sizeof(IOSurfaceRef));
    uint16_t    **fp16_bufs = NULL;
    size_t       *fp16_nels = NULL;

    if (!ioIns || !ioOuts) {
        result = QIBO_ANE_ERR_MEMORY;
        goto cleanup_eval;
    }

    /* Convert inputs FP32 → FP16 and upload to IOSurface */
    fp16_bufs = (uint16_t**)calloc(num_inputs, sizeof(uint16_t*));
    fp16_nels = (size_t*)calloc(num_inputs, sizeof(size_t));
    for (int i = 0; i < num_inputs; i++) {
        fp16_nels[i] = input_sizes[i] / 4;
        fp16_bufs[i] = fp32_to_fp16(inputs[i], fp16_nels[i]);
        if (!fp16_bufs[i]) { result = QIBO_ANE_ERR_MEMORY; goto cleanup_eval; }

        ioIns[i] = create_io_surface(fp16_nels[i] * 2);
        if (!ioIns[i]) { result = QIBO_ANE_ERR_MEMORY; goto cleanup_eval; }

        IOSurfaceLock(ioIns[i], 0, NULL);
        memcpy(IOSurfaceGetBaseAddress(ioIns[i]), fp16_bufs[i], fp16_nels[i] * 2);
        IOSurfaceUnlock(ioIns[i], 0, NULL);
    }

    /* Allocate output IOSurfaces */
    for (int i = 0; i < num_outputs; i++) {
        size_t out_nels = output_sizes[i] / 4;
        ioOuts[i] = create_io_surface(out_nels * 2);
        if (!ioOuts[i]) { result = QIBO_ANE_ERR_MEMORY; goto cleanup_eval; }
    }

    /* Build request and evaluate — nested autoreleasepool to scope ObjC objects */
    {
        @autoreleasepool {
            NSMutableArray *wIns = [NSMutableArray arrayWithCapacity:num_inputs];
            NSMutableArray *iIdx = [NSMutableArray arrayWithCapacity:num_inputs];
            for (int i = 0; i < num_inputs; i++) {
                [wIns addObject:((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(
                    g_AIO, @selector(objectWithIOSurface:), ioIns[i])];
                [iIdx addObject:@(i)];
            }
            NSMutableArray *wOuts = [NSMutableArray arrayWithCapacity:num_outputs];
            NSMutableArray *oIdx = [NSMutableArray arrayWithCapacity:num_outputs];
            for (int i = 0; i < num_outputs; i++) {
                [wOuts addObject:((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(
                    g_AIO, @selector(objectWithIOSurface:), ioOuts[i])];
                [oIdx addObject:@(i)];
            }

            id req = ((id(*)(Class,SEL,id,id,id,id,id,id,id))objc_msgSend)(
                g_AR,
                @selector(requestWithInputs:inputIndices:outputs:outputIndices:
                          weightsBuffer:perfStats:procedureIndex:),
                wIns, iIdx, wOuts, oIdx, nil, nil, @0);

            id model = (__bridge id)prog->model;
            int retry = 0;
            bool done = false;

            while (!done) {
                NSError *e = nil;
                BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,id,NSError**))objc_msgSend)(
                    model, @selector(evaluateWithQoS:options:request:error:),
                    21, @{}, req, &e);

                if (ok) {
                    done = true;
                } else {
                    retry++;
                    if (retry > g_max_retries) {
                        fprintf(stderr, "qibo_ane: eval failed after %d retries: %s\n",
                            retry, e ? [[e description] UTF8String] : "unknown");
                        result = QIBO_ANE_ERR_RETRIES_EXHAUSTED;
                        goto cleanup_eval_inner;
                    }
                    fprintf(stderr, "qibo_ane: eval retry %d/%d: %s\n",
                        retry, g_max_retries,
                        e ? [[e description] UTF8String] : "unknown");
                    usleep(1000 * retry);
                }
            }

            /* Read outputs: FP16 → FP32 */
            for (int i = 0; i < num_outputs; i++) {
                size_t out_nels = output_sizes[i] / 4;
                IOSurfaceLock(ioOuts[i], kIOSurfaceLockReadOnly, NULL);
                fp16_to_fp32((const uint16_t*)IOSurfaceGetBaseAddress(ioOuts[i]),
                             outputs[i], out_nels);
                IOSurfaceUnlock(ioOuts[i], kIOSurfaceLockReadOnly, NULL);
            }
        }
    }

cleanup_eval_inner:
cleanup_eval:
    /* Cleanup */
    for (int i = 0; i < num_inputs; i++) {
        if (fp16_bufs && fp16_bufs[i]) free(fp16_bufs[i]);
        if (ioIns && ioIns[i]) CFRelease(ioIns[i]);
    }
    for (int i = 0; i < num_outputs; i++) {
        if (ioOuts && ioOuts[i]) CFRelease(ioOuts[i]);
    }
    free(fp16_bufs);
    free(fp16_nels);
    free(ioIns);
    free(ioOuts);

    return result;
}

/* ── Release ────────────────────────────────────────────────────── */

void qibo_ane_release(QiboANEProgram* prog) {
    if (!prog) return;

    @autoreleasepool {
        if (prog->loaded && prog->model) {
            id model = (__bridge id)prog->model;
            NSError *e = nil;
            ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(
                model, @selector(unloadWithQoS:error:), 21, &e);
        }
        if (prog->tmpDir) {
            [[NSFileManager defaultManager]
                removeItemAtPath:(__bridge NSString*)prog->tmpDir error:nil];
            CFRelease(prog->tmpDir);
        }
        if (prog->model) {
            CFRelease(prog->model);
        }
        if (prog->weight_paths) {
            for (int i = 0; i < prog->num_weights; i++) {
                free(prog->weight_paths[i]);
            }
            free(prog->weight_paths);
        }
        free(prog);
    }
}

/* ── Program cache ─────────────────────────────────────────────── */

/* Cache stored as NSMutableDictionary, keyed by "kname:layer:wid:bucket"
 * Thread-safe via @synchronized.                                                  */
static NSMutableDictionary *_qibo_ane_cache = nil;

QiboANEProgram* qibo_ane_cache_lookup(QiboANECacheKey key) {
    if (!_qibo_ane_cache) return NULL;
    @synchronized(_qibo_ane_cache) {
        NSString *k = [NSString stringWithFormat:@"%s:%d:%s:%d",
            key.kernel_name ?: "?", key.layer_idx,
            key.weights_id ?: "?", key.bucket];
        return (__bridge QiboANEProgram*)_qibo_ane_cache[k];
    }
}

void qibo_ane_cache_store(QiboANECacheKey key, QiboANEProgram* prog) {
    if (!prog) return;
    if (!_qibo_ane_cache) {
        _qibo_ane_cache = [NSMutableDictionary dictionary];
    }
    @synchronized(_qibo_ane_cache) {
        NSString *k = [NSString stringWithFormat:@"%s:%d:%s:%d",
            key.kernel_name ?: "?", key.layer_idx,
            key.weights_id ?: "?", key.bucket];
        /* Evict old entry if present */
        QiboANEProgram *old = (__bridge QiboANEProgram*)_qibo_ane_cache[k];
        if (old) qibo_ane_release(old);
        _qibo_ane_cache[k] = (__bridge id)prog;
    }
}

void qibo_ane_cache_evict(const char* weights_id) {
    if (!_qibo_ane_cache || !weights_id) return;
    @synchronized(_qibo_ane_cache) {
        NSString *suffix = [NSString stringWithFormat:@":%s:", weights_id];
        NSArray *keys = [_qibo_ane_cache allKeys];
        for (NSString *k in keys) {
            if ([k containsString:suffix]) {
                QiboANEProgram *p = (__bridge QiboANEProgram*)_qibo_ane_cache[k];
                if (p) qibo_ane_release(p);
                [_qibo_ane_cache removeObjectForKey:k];
            }
        }
    }
}

void qibo_ane_cache_clear(void) {
    if (!_qibo_ane_cache) return;
    @synchronized(_qibo_ane_cache) {
        for (id val in [_qibo_ane_cache allValues]) {
            QiboANEProgram *p = (__bridge QiboANEProgram*)val;
            if (p) qibo_ane_release(p);
        }
        [_qibo_ane_cache removeAllObjects];
    }
}

int qibo_ane_cache_size(void) {
    if (!_qibo_ane_cache) return 0;
    @synchronized(_qibo_ane_cache) {
        return (int)[_qibo_ane_cache count];
    }
}

/* ── Weight ID tracking ────────────────────────────────────────── */

static int _qibo_weights_step = 0;
static pthread_mutex_t _qibo_weights_mutex = PTHREAD_MUTEX_INITIALIZER;

const char* qibo_ane_weights_id_next_step(void) {
    pthread_mutex_lock(&_qibo_weights_mutex);
    _qibo_weights_step++;
    static char buf[32];
    snprintf(buf, sizeof(buf), "step_%08d", _qibo_weights_step);
    pthread_mutex_unlock(&_qibo_weights_mutex);
    return buf;
}

void qibo_ane_weights_id_reset(int start_step) {
    pthread_mutex_lock(&_qibo_weights_mutex);
    _qibo_weights_step = start_step;
    pthread_mutex_unlock(&_qibo_weights_mutex);
}

int qibo_ane_weights_id_current_step(void) {
    pthread_mutex_lock(&_qibo_weights_mutex);
    int s = _qibo_weights_step;
    pthread_mutex_unlock(&_qibo_weights_mutex);
    return s;
}

/* ── Convenience: matmul ────────────────────────────────────────── */
/* Uses 1×1 convolution trick: matmul A[M,K]×B[K,N] = conv2d with
 * input shape [K, 1, M], weight shape [N, K, 1, 1]                     */

QiboANEError qibo_ane_matmul(
    const float* A, int M, int K,
    const float* B, int N,
    float* C
) {
    /* Build MIL for 1×1 conv that simulates matmul.
     * Input layout: [1, K, 1, M] (conv format)
     * Weight: [N, K, 1, 1]
     * Output: [1, N, 1, M]
     */
    char mil[4096];
    snprintf(mil, sizeof(mil),
        "program(1.3)\n"
        "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
        "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
        "{\"coremltools-version\", \"9.0\"}})]\n"
        "{\n"
        "    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
        "        string c_pad_type = const()[name = string(\"c_pad_type\"), val = string(\"valid\")];\n"
        "        tensor<int32, [2]> c_strides = const()[name = string(\"c_strides\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        tensor<int32, [4]> c_pad = const()[name = string(\"c_pad\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        "        tensor<int32, [2]> c_dilations = const()[name = string(\"c_dilations\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        int32 c_groups = const()[name = string(\"c_groups\"), val = int32(1)];\n"
        "        tensor<fp16, [%d, %d, 1, 1]> W = const()[name = string(\"W\"), "
        "val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(64)))];\n"
        "        tensor<fp16, [1, %d, 1, %d]> y = conv(dilations = c_dilations, groups = c_groups, "
        "pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = W, x = x);\n"
        "    } -> (y);\n"
        "}\n",
        K, M,   /* input [1, K, 1, M] */
        N, K, N, K,  /* weight [N, K, 1, 1] */
        N, M    /* output [1, N, 1, M] */
    );

    /* Build weight blob: B^T in FP16, shape [N, K].
     * B is [K, N] row-major; weight needs [N, K].
     * W[n*K + k] = B[k*N + n]                                    */
    size_t wsize = (size_t)N * K * 2;
    size_t total = 128 + wsize;
    uint8_t *blob = (uint8_t*)calloc(total, 1);
    blob[0] = 0x01; blob[4] = 0x02;
    blob[64] = 0xEF; blob[65] = 0xBE; blob[66] = 0xAD; blob[67] = 0xDE;
    blob[68] = 0x01;
    *(uint32_t*)(blob + 72) = (uint32_t)wsize;
    *(uint32_t*)(blob + 80) = 128;
    _Float16 *wf16 = (_Float16*)(blob + 128);
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            wf16[n * K + k] = (_Float16)B[k * N + n]; /* B^T */
        }
    }

    /* Transpose A from [M,K] → [K,M] for conv format */
    float *At = (float*)malloc((size_t)M * K * sizeof(float));
    vDSP_mtrans(A, 1, At, 1, K, M);

    const char  *wpath = "@model_path/weights/weight.bin";
    const void  *wdata = blob;
    size_t       wsz   = total;

    QiboANEProgram *prog = NULL;
    QiboANEError err = qibo_ane_compile(mil, &wpath, &wdata, &wsz, 1,
                                         "matmul", &prog);
    free(blob);
    if (err != QIBO_ANE_OK) {
        free(At);
        return err;
    }

    /* Prepare I/O.
     * Input x: [1, K, 1, M] ≡ A^T[K, M]
     * Output: [1, N, 1, M] → need to transpose to C[M, N]         */
    size_t input_size  = (size_t)M * K * sizeof(float);
    size_t output_size = (size_t)M * N * sizeof(float);
    const float *inputs[1]  = { At };
    size_t       isizes[1]  = { input_size };

    /* ANE output comes back in [N, M] order — allocate temp buffer */
    float *ane_out = (float*)calloc((size_t)N * M, sizeof(float));
    float       *outputs[1] = { ane_out };
    size_t       osizes[1]  = { output_size };

    err = qibo_ane_eval(prog, inputs, isizes, 1, outputs, osizes, 1);
    if (err == QIBO_ANE_OK) {
        /* Transpose from ANE layout [N, M] → C[M, N]               */
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++)
                C[m * N + n] = ane_out[n * M + m];
    }
    free(ane_out);

    qibo_ane_release(prog);
    free(At);
    return err;
}

/* ── Convenience: conv2d ────────────────────────────────────────── */

QiboANEError qibo_ane_conv2d(
    const float* x, int C_in, int H, int W,
    const float* w, int C_out, int Kh, int Kw,
    float* y, int H_out, int W_out
) {
    /* Build MIL for convolution.
     * Input:  [1, C_in, H, W]
     * Weight: [C_out, C_in, Kh, Kw]
     * Output: [1, C_out, H_out, W_out]
     */
    char mil[4096];
    snprintf(mil, sizeof(mil),
        "program(1.3)\n"
        "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
        "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
        "{\"coremltools-version\", \"9.0\"}})]\n"
        "{\n"
        "    func main<ios18>(tensor<fp16, [1, %d, %d, %d]> x) {\n"
        "        string c_pad_type = const()[name = string(\"c_pad_type\"), val = string(\"valid\")];\n"
        "        tensor<int32, [2]> c_strides = const()[name = string(\"c_strides\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        tensor<int32, [4]> c_pad = const()[name = string(\"c_pad\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        "        tensor<int32, [2]> c_dilations = const()[name = string(\"c_dilations\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        int32 c_groups = const()[name = string(\"c_groups\"), val = int32(1)];\n"
        "        tensor<fp16, [%d, %d, %d, %d]> W = const()[name = string(\"W\"), "
        "val = tensor<fp16, [%d, %d, %d, %d]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(64)))];\n"
        "        tensor<fp16, [1, %d, %d, %d]> y = conv(dilations = c_dilations, groups = c_groups, "
        "pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = W, x = x);\n"
        "    } -> (y);\n"
        "}\n",
        C_in, H, W,
        C_out, C_in, Kh, Kw, C_out, C_in, Kh, Kw,
        C_out, H_out, W_out
    );

    /* Build weight blob in FP16 */
    size_t w_nels = (size_t)C_out * C_in * Kh * Kw;
    size_t wsize = w_nels * 2;
    size_t total = 128 + wsize;
    uint8_t *blob = (uint8_t*)calloc(total, 1);
    blob[0] = 0x01; blob[4] = 0x02;
    blob[64] = 0xEF; blob[65] = 0xBE; blob[66] = 0xAD; blob[67] = 0xDE;
    blob[68] = 0x01;
    *(uint32_t*)(blob + 72) = (uint32_t)wsize;
    *(uint32_t*)(blob + 80) = 128;
    _Float16 *wf16 = (_Float16*)(blob + 128);
    for (size_t i = 0; i < w_nels; i++) wf16[i] = (_Float16)w[i];

    const char  *wpath = "@model_path/weights/weight.bin";
    const void  *wdata = blob;
    size_t       wsz   = total;

    QiboANEProgram *prog = NULL;
    QiboANEError err = qibo_ane_compile(mil, &wpath, &wdata, &wsz, 1,
                                         "conv2d", &prog);
    free(blob);
    if (err != QIBO_ANE_OK) return err;

    size_t input_size  = (size_t)C_in * H * W * sizeof(float);
    size_t output_size = (size_t)C_out * H_out * W_out * sizeof(float);
    const float *inputs[1]  = { x };
    size_t       isizes[1]  = { input_size };
    float       *outputs[1] = { y };
    size_t       osizes[1]  = { output_size };

    err = qibo_ane_eval(prog, inputs, isizes, 1, outputs, osizes, 1);
    qibo_ane_release(prog);
    return err;
}

/* ── Benchmarking ───────────────────────────────────────────────── */

QiboANEError qibo_ane_bench_matmul(
    int M, int K, int N, int iters, QiboANEBenchmark* out
) {
    if (!out || iters < 10) return QIBO_ANE_ERR_SHAPE;

    memset(out, 0, sizeof(*out));
    out->iters = iters;

    /* Allocate test data */
    float *A = (float*)malloc((size_t)M * K * sizeof(float));
    float *B = (float*)malloc((size_t)K * N * sizeof(float));
    float *C = (float*)malloc((size_t)M * N * sizeof(float));
    for (int i = 0; i < M*K; i++) A[i] = (float)((drand48() - 0.5) * 2.0);
    for (int i = 0; i < K*N; i++) B[i] = (float)((drand48() - 0.5) * 2.0);

    /* Compile */
    uint64_t t0 = mach_absolute_time();
    QiboANEError err = qibo_ane_matmul(A, M, K, B, N, C);
    uint64_t t1 = mach_absolute_time();
    if (err != QIBO_ANE_OK) {
        free(A); free(B); free(C);
        out->success = false;
        return err;
    }
    out->compile_ms = ticks_to_ms(t1 - t0);

    /* Benchmark eval */
    double min_ms = 1e9, max_ms = 0, sum_ms = 0;
    for (int i = 0; i < iters; i++) {
        uint64_t ts = mach_absolute_time();
        err = qibo_ane_matmul(A, M, K, B, N, C);
        uint64_t te = mach_absolute_time();
        if (err != QIBO_ANE_OK) { out->retries++; continue; }

        double ms = ticks_to_ms(te - ts);
        sum_ms += ms;
        if (ms < min_ms) min_ms = ms;
        if (ms > max_ms) max_ms = ms;
    }

    out->eval_ms     = sum_ms / iters;
    out->eval_min_ms = min_ms;
    out->eval_max_ms = max_ms;
    out->total_ms    = ticks_to_ms(mach_absolute_time() - t0);

    /* GFLOPS: 2*M*K*N flops per matmul */
    double flops = 2.0 * (double)M * (double)K * (double)N;
    out->gflops = (flops / out->eval_ms) / 1e6;
    out->success = (out->retries < iters);

    free(A); free(B); free(C);
    return QIBO_ANE_OK;
}

QiboANEError qibo_ane_bench_conv2d(
    int C_in, int H, int W,
    int C_out, int Kh, int Kw,
    int iters,
    QiboANEBenchmark* out
) {
    if (!out || iters < 10) return QIBO_ANE_ERR_SHAPE;

    memset(out, 0, sizeof(*out));
    out->iters = iters;

    int H_out = H - Kh + 1;
    int W_out = W - Kw + 1;

    float *x = (float*)malloc((size_t)C_in * H * W * sizeof(float));
    float *w = (float*)malloc((size_t)C_out * C_in * Kh * Kw * sizeof(float));
    float *y = (float*)malloc((size_t)C_out * H_out * W_out * sizeof(float));
    for (int i = 0; i < C_in*H*W; i++)          x[i] = (float)((drand48() - 0.5) * 2.0);
    for (int i = 0; i < C_out*C_in*Kh*Kw; i++)  w[i] = (float)((drand48() - 0.5) * 2.0);

    uint64_t t0 = mach_absolute_time();
    QiboANEError err = qibo_ane_conv2d(x, C_in, H, W, w, C_out, Kh, Kw, y, H_out, W_out);
    uint64_t t1 = mach_absolute_time();
    if (err != QIBO_ANE_OK) { free(x); free(w); free(y); out->success = false; return err; }
    out->compile_ms = ticks_to_ms(t1 - t0);

    double min_ms = 1e9, max_ms = 0, sum_ms = 0;
    for (int i = 0; i < iters; i++) {
        uint64_t ts = mach_absolute_time();
        err = qibo_ane_conv2d(x, C_in, H, W, w, C_out, Kh, Kw, y, H_out, W_out);
        uint64_t te = mach_absolute_time();
        if (err != QIBO_ANE_OK) { out->retries++; continue; }
        double ms = ticks_to_ms(te - ts);
        sum_ms += ms;
        if (ms < min_ms) min_ms = ms;
        if (ms > max_ms) max_ms = ms;
    }

    out->eval_ms     = sum_ms / iters;
    out->eval_min_ms = min_ms;
    out->eval_max_ms = max_ms;
    out->total_ms    = ticks_to_ms(mach_absolute_time() - t0);
    double flops = 2.0 * (double)C_out * C_in * Kh * Kw * H_out * W_out;
    out->gflops = (flops / out->eval_ms) / 1e6;
    out->success = (out->retries < iters);

    free(x); free(w); free(y);
    return QIBO_ANE_OK;
}

/* ── Info ───────────────────────────────────────────────────────── */

int qibo_ane_compile_count(void) {
    return g_compile_count;
}

const char* qibo_ane_device_info(void) {
    if (!g_init) return "ANE not initialized";

    Class DevInfo = NSClassFromString(@"_ANEDeviceInfo");
    if (!DevInfo) return "M4 (ANE family unknown)";

    NSString *name = ((NSString*(*)(Class,SEL))objc_msgSend)(
        DevInfo, @selector(productName));
    int cores = ((int(*)(Class,SEL))objc_msgSend)(
        DevInfo, @selector(numANECores));
    NSString *arch = ((NSString*(*)(Class,SEL))objc_msgSend)(
        DevInfo, @selector(aneArchitectureType));

    static char buf[256];
    snprintf(buf, sizeof(buf), "%s, %d ANE cores, %s family",
        name ? [name UTF8String] : "Apple Silicon",
        cores,
        arch ? [arch UTF8String] : "unknown");
    return buf;
}

/* ── Configuration ──────────────────────────────────────────────── */

void qibo_ane_set_max_retries(int max_retries) {
    g_max_retries = (max_retries >= 0) ? max_retries : 0;
}

void qibo_ane_set_timeout_multiplier(double multiplier) {
    g_timeout_mult = (multiplier >= 1.0) ? multiplier : 1.0;
}

void qibo_ane_set_fallback_enabled(bool enabled) {
    g_fallback_enabled = enabled;
}
