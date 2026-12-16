#ifndef BENCH_EVENTS_H
#define BENCH_EVENTS_H
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Client stderr is private to one process. Keep a failed handshake's start
 * even if the controller later has to terminate the process. */
static inline void bench_event(const char *event) {
    if (getenv("BENCH_CLIENT")) {
        struct timespec t;
        clock_gettime(CLOCK_MONOTONIC, &t);
        fprintf(stderr, "BENCH %s %lld%09ld\n", event, (long long)t.tv_sec, t.tv_nsec);
    }
}

static inline unsigned bench_messages(void) {
    const char *s = getenv("BENCH_MESSAGES");
    return s ? (unsigned)strtoul(s, NULL, 10) : 1;
}
#endif
