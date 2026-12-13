// Offline diagnostics for the 64 planar future poses, spaced by 100 ms.
// The ego origin and heading at t=0 are both zero. Derivatives use
// differences between adjacent samples, with no assumed initial velocity.
#include <math.h>
#include <string.h>

int ck_edge_metrics(const float *xyz, const float *rotation, double *out) {
    if (!xyz || !rotation || !out)
        return -1;
    double length = 0, max_speed = 0, max_accel = 0, max_jerk = 0, max_rate = 0, max_slip = 0,
           yaw = 0;
    double x = 0, y = 0, vx = 0, vy = 0, ax = 0, ay = 0, previous = 0;
    for (int i = 0; i < 64; i++) {
        const float *p = xyz + i * 3, *r = rotation + i * 9;
        for (int j = 0; j < 3; j++)
            if (!isfinite(p[j]))
                return -2;
        for (int j = 0; j < 9; j++)
            if (!isfinite(r[j]))
                return -2;
        if (fabs(hypot(r[0], r[3]) - 1) > 1e-4)
            return -3;
        double angle = atan2(r[3], r[0]), delta = remainder(angle - previous, 2 * M_PI);
        double dx = p[0] - x, dy = p[1] - y, distance = hypot(dx, dy);
        double u = dx * 10, v = dy * 10, a = (u - vx) * 10, b = (v - vy) * 10;
        length += distance;
        max_speed = fmax(max_speed, 10 * distance);
        if (i >= 1)
            max_accel = fmax(max_accel, hypot(a, b));
        if (i >= 2)
            max_jerk = fmax(max_jerk, 10 * hypot(a - ax, b - ay));
        max_rate = fmax(max_rate, fabs(delta) * 10);
        if (distance >= .01)
            max_slip =
                fmax(max_slip, fabs(remainder(atan2(dy, dx) - (previous + .5 * delta), 2 * M_PI)));
        yaw += delta;
        x = p[0];
        y = p[1];
        vx = u;
        vy = v;
        ax = a;
        ay = b;
        previous = angle;
    }
    const double result[] = {length, max_speed, max_accel, max_jerk, max_rate, max_slip, yaw, y};
    memcpy(out, result, sizeof(result));
    return 0;
}
