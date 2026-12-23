/* PixelFlow - report.h : console summary and machine-readable JSON report. */
#ifndef PIXELFLOW_REPORT_H
#define PIXELFLOW_REPORT_H

#include <stdbool.h>
#include <stddef.h>

#include "pixelflow/engine.h"

#define PF_TEXT_LEN 1024

typedef struct PfRunInfo {
    PfMode mode;
    int processes;
    PfExecConfig cfg;
    char input[PF_TEXT_LEN];    /* path or "generated:WxH" */
    char output[PF_TEXT_LEN];
    char pipeline[PF_TEXT_LEN];
    int width, height, channelsIn, channelsOut;
    int repeats;
    double loadMs, saveMs;
    double* runTotalsMs;        /* every timed repetition */
    int runCount;
    PfRunResult best;           /* fastest repetition */

    bool verified;              /* compared with sequential reference? */
    bool verifyPassed;
    int maxPixelDiff;
    bool statsMatch;
    double baselineMs;          /* sequential reference time (if verified) */
} PfRunInfo;

/* Build capabilities as one line of JSON. */
void pf_build_info_json(char* buf, size_t bufLen);
void pf_print_report(const PfRunInfo* info);
bool pf_write_json_report(const char* path, const PfRunInfo* info, char* err, size_t errLen);


#endif /* PIXELFLOW_REPORT_H */
