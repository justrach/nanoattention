#include "cohere_asr.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    printf("cohere_asr_version=%s\n", cohere_asr_version());
    if (argc < 3) {
        fprintf(stderr, "Usage: %s CHECKPOINT_DIR CLIP.wav [lang] [--timestamps]\n", argv[0]);
        /* Without args, verify API links & NULL-handling cleanly on iOS Simulator. */
        if (cohere_asr_open(NULL) != NULL) return 1;
        if (cohere_asr_backend_name(NULL)[0] != '\0') return 1;
        if (cohere_asr_working_set_bytes(NULL) != 0) return 1;
        if (cohere_asr_available_memory_bytes(NULL) != 0) return 1;
        if (cohere_asr_supports_timestamps(NULL) != 0) return 1;
        CohereAsrTranscript dummy = {0};
        if (cohere_asr_transcribe_detailed(NULL, NULL, 0, NULL, 1, &dummy) == 0) return 1;
        cohere_asr_free_transcript(&dummy);
        printf("null check last_error=%s\n", cohere_asr_last_error());
        return 0;
    }

    const char *ckpt = argv[1];
    const char *wav = argv[2];
    const char *lang = "auto";
    int want_timestamps = 0;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--timestamps") == 0) {
            want_timestamps = 1;
        } else {
            lang = argv[i];
        }
    }

    CohereAsrModel *model = cohere_asr_open(ckpt);
    if (!model) {
        fprintf(stderr, "cohere_asr_open failed: %s\n", cohere_asr_last_error());
        return 1;
    }
    int supports_ts = cohere_asr_supports_timestamps(model);
    printf("device=%s backend=%s working_set_mb=%llu avail_mem_mb=%llu supports_timestamps=%d\n",
           cohere_asr_device_name(model),
           cohere_asr_backend_name(model),
           (unsigned long long)(cohere_asr_working_set_bytes(model) >> 20),
           (unsigned long long)(cohere_asr_available_memory_bytes(model) >> 20),
           supports_ts);

    CohereAsrOptions opts = {
        .language = lang,
        .mode = "clean",
        .punctuation = 1,
    };
    if (want_timestamps) {
        CohereAsrTranscript res = {0};
        if (cohere_asr_transcribe_wav_detailed(model, wav, &opts, 1, &res) != 0) {
            fprintf(stderr, "cohere_asr_transcribe_wav_detailed failed: %s\n", cohere_asr_last_error());
            cohere_asr_free_transcript(&res);
            cohere_asr_close(model);
            return 1;
        }
        printf("transcript=%s\nword_count=%zu unaligned=%zu heads_ms=%.2f align_ms=%.2f\n",
               res.text ? res.text : "",
               res.word_count,
               res.unaligned_words,
               res.heads_s * 1000.0,
               res.align_s * 1000.0);
        for (size_t i = 0; i < res.word_count; i++) {
            printf("  word[%zu]: %.2f..%.2f %s\n", i, res.words[i].start_s, res.words[i].end_s, res.words[i].text);
        }
        cohere_asr_free_transcript(&res);
    } else {
        char *text = NULL;
        if (cohere_asr_transcribe_wav(model, wav, &opts, &text) != 0) {
            fprintf(stderr, "cohere_asr_transcribe_wav failed: %s\n", cohere_asr_last_error());
            cohere_asr_close(model);
            return 1;
        }
        printf("transcript=%s\n", text ? text : "");
        cohere_asr_free_text(text);
    }
    cohere_asr_close(model);
    return 0;
}
