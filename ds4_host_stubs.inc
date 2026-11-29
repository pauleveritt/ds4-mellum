/* ds4-engine's demo host links nine entry points that only the qwen35 product
 * base implements (DFlash, verify, payloads).  This tree runs Mellum only, so
 * they answer as e7b77ed does for a Mellum session: no DFlash, no payloads,
 * verify and draft refused, zero stats.  DS4_VERIFY_MODE_OFF is the ordinary
 * numerics, so asking for it succeeds.  Included at the end of ds4.c. */

#define DS4_HOST_STUB_ERR "not supported by this engine (Mellum only)"

static void ds4_host_stub_err(char *err, size_t errlen) {
    if (err && errlen) snprintf(err, errlen, "%s", DS4_HOST_STUB_ERR);
}

bool ds4_engine_has_dflash(ds4_engine *e) {
    (void)e;
    return false;
}

int ds4_engine_verify_rows(ds4_engine *e) {
    (void)e;
    return 0;
}

int ds4_session_set_verify_mode(ds4_session *s, int mode) {
    (void)s;
    return mode == DS4_VERIFY_MODE_OFF ? 0 : 1;
}

int ds4_session_verify(ds4_session *s, int anchor, const int *draft, int n_draft,
                       char *err, size_t errlen) {
    (void)s; (void)anchor; (void)draft; (void)n_draft;
    ds4_host_stub_err(err, errlen);
    return 1;
}

int ds4_session_verify_select(ds4_session *s, int row) {
    (void)s; (void)row;
    return 1;
}

int ds4_session_verify_commit(ds4_session *s, int n_rows, char *err, size_t errlen) {
    (void)s; (void)n_rows;
    ds4_host_stub_err(err, errlen);
    return 1;
}

void ds4_session_spec_stats(ds4_session *s, ds4_spec_stats *out) {
    (void)s;
    if (out) memset(out, 0, sizeof(*out));
}

int ds4_session_dflash_draft(ds4_session *s, int anchor, int n_max, int *draft,
                             char *err, size_t errlen) {
    (void)s; (void)anchor; (void)n_max; (void)draft;
    ds4_host_stub_err(err, errlen);
    return -1;
}

bool ds4_session_supports_payload(ds4_session *s) {
    (void)s;
    return false;
}
