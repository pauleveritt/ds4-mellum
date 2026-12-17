/* Drops a file's page-cache pages (msync(MS_INVALIDATE) over a read-only shared mapping, as the S4 spike found) and
 * prints the resident share before and after.  The file is not written. */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
static double resident(void *p, size_t n, size_t page) {
    size_t pages = (n + page - 1) / page, in = 0;
    char *v = malloc(pages);
    if (!v || mincore(p, n, v) != 0) return -1;
    for (size_t i = 0; i < pages; i++) in += (v[i] & MINCORE_INCORE) != 0;
    free(v);
    return 100.0 * (double)in / (double)pages;
}
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    int fd = open(argv[1], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) return 1;
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) return 1;
    size_t page = (size_t)getpagesize();
    double before = resident(p, (size_t)st.st_size, page);
    int rc = msync(p, (size_t)st.st_size, MS_INVALIDATE);
    printf("resident before %.2f%% after %.2f%% msync rc %d\n", before, resident(p, (size_t)st.st_size, page), rc);
    return rc != 0;
}
