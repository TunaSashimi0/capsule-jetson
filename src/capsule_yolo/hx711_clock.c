/* Keep each HX711 clock pulse out of Python's GIL handoff between ioctls.
 * Uses the existing Jetson.GPIO-owned Linux GPIO v1 line handle. No pins are
 * requested or reconfigured here. Return 1 for an overlong pulse, -errno for
 * an I/O error, or 0 for a valid pulse. Linux scheduling is still checked.
 */
#include <errno.h>
#include <linux/gpio.h>
#include <stdint.h>
#include <sys/ioctl.h>
#include <time.h>

int hx711_clock_pulse(int handle)
{
    struct gpiohandle_data high = {{1}};
    struct gpiohandle_data low = {{0}};
    struct timespec started, ended;
    if (clock_gettime(CLOCK_MONOTONIC, &started) < 0)
        return -errno;
    int raised = ioctl(handle, GPIOHANDLE_SET_LINE_VALUES_IOCTL, &high);
    int raise_error = errno;
    /* Always attempt to lower the clock, even if the first ioctl failed. */
    if (ioctl(handle, GPIOHANDLE_SET_LINE_VALUES_IOCTL, &low) < 0)
        return -errno;
    if (raised < 0)
        return -raise_error;
    if (clock_gettime(CLOCK_MONOTONIC, &ended) < 0)
        return -errno;
    int64_t elapsed = (int64_t)(ended.tv_sec - started.tv_sec) * 1000000000LL
                      + ended.tv_nsec - started.tv_nsec;
    return elapsed > 50000 ? 1 : 0;
}
