// E55f, Linux x86-64, 512-byte direct I/O. Each worker owns its queue.
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

namespace {
constexpr int depth = 256;
struct Queue {
    aio_context_t ctx = 0;
    alignas(4096) char bytes[depth][1024];
    void reset() {
        if (ctx) syscall(SYS_io_destroy, ctx);
        ctx = 0;
    }
    ~Queue() { reset(); }
};
struct Slice {
    long offset;
    char *dst;
    int width;
};
}

extern "C" int gather(int fd, long weight, long scale, long rows, const long *ids,
                      long n, char *w, char *s) {
    thread_local Queue queue;
    if (!queue.ctx && syscall(SYS_io_setup, depth, &queue.ctx)) return -errno;
    std::vector<Slice> slices;
    slices.reserve(2*n);
    for (long i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= rows) return -EINVAL;
        slices.push_back({weight + ids[i]*256, w + i*256, 256});
        slices.push_back({scale + ids[i]*8, s + i*8, 8});
    }
    std::sort(slices.begin(), slices.end(), [](auto a, auto b) { return a.offset < b.offset; });
    iocb requests[depth]{};
    iocb *batch[depth];
    io_event events[depth];
    size_t bounds[depth+1];
    for (size_t k = 0; k < slices.size();) {
        int count = 0;
        while (count < depth && k < slices.size()) {
            bounds[count] = k;
            auto &req = requests[count];
            req.aio_data = count;
            req.aio_lio_opcode = IOCB_CMD_PREAD;
            req.aio_fildes = fd;
            req.aio_buf = reinterpret_cast<unsigned long>(queue.bytes[count]);
            req.aio_offset = slices[k].offset & ~511L;
            long end = 0;
            do {
                end = std::max(end, slices[k].offset + slices[k].width);
                ++k;
            } while (k < slices.size() && slices[k].offset < req.aio_offset + 512);
            req.aio_nbytes = (end - req.aio_offset + 511) & ~511L;
            batch[count] = &req;
            ++count;
        }
        bounds[count] = k;
        int sent = 0, done = 0;
        while (done < count) {
            long rc;
            if (sent < count) {
                rc = syscall(SYS_io_submit, queue.ctx, count - sent, batch + sent);
                if (rc < 0 && errno == EINTR) continue;
                if (rc > 0) sent += rc;
                else if (sent == done || errno != EAGAIN) {
                    queue.reset();
                    return -EIO;
                }
            }
            rc = syscall(SYS_io_getevents, queue.ctx, 1, sent - done, events, nullptr);
            if (rc < 0 && errno == EINTR) continue;
            if (rc <= 0) {
                queue.reset();
                return -EIO;
            }
            done += rc;
            for (long i = 0; i < rc; ++i) {
                const auto slot = events[i].data;
                for (size_t j = bounds[slot]; j < bounds[slot+1]; ++j) {
                    auto part = slices[j];
                    long from = part.offset - requests[slot].aio_offset;
                    if (events[i].res < from + part.width) {
                        queue.reset();
                        return -EIO;
                    }
                    memcpy(part.dst, queue.bytes[slot] + from, part.width);
                }
            }
        }
    }
    return 0;
}
