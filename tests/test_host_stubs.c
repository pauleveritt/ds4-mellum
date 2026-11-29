/* ds4-engine's demo host links nine qwen35-only entry points (DFlash, verify,
 * payloads).  This Mellum-only build answers them as e7b77ed does for a Mellum
 * session: no DFlash, no payloads, verify and draft refused, zero stats. */
#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "ds4.h"

int main(void) {
    assert(!ds4_engine_has_dflash(NULL));
    assert(ds4_engine_verify_rows(NULL) == 0);
    assert(ds4_session_set_verify_mode(NULL, DS4_VERIFY_MODE_MMA) != 0);
    assert(ds4_session_set_verify_mode(NULL, DS4_VERIFY_MODE_OFF) == 0); /* off is a no-op */

    char err[128] = "";
    int draft[8] = {0};
    assert(ds4_session_verify(NULL, 1, draft, 1, err, sizeof err) != 0 && err[0]);
    assert(ds4_session_verify_select(NULL, 0) != 0);
    err[0] = 0;
    assert(ds4_session_verify_commit(NULL, 1, err, sizeof err) != 0 && err[0]);
    err[0] = 0;
    assert(ds4_session_dflash_draft(NULL, 1, 7, draft, err, sizeof err) == -1 && err[0]);
    assert(strcmp(err, "not supported by this engine (Mellum only)") == 0);

    ds4_spec_stats st;
    memset(&st, 0xff, sizeof st);
    ds4_session_spec_stats(NULL, &st);
    ds4_spec_stats zero;
    memset(&zero, 0, sizeof zero);
    assert(memcmp(&st, &zero, sizeof st) == 0);

    assert(!ds4_session_supports_payload(NULL));
    puts("test_host_stubs: OK");
    return 0;
}
