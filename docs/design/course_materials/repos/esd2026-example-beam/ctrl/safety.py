"""End-zone guard: if the ball gets close to an end stopper, tilt it back.

Takes the position from hw.tof.to_mm() like the controller does. Before the
Day 3 audit this module converted the raw reading with its own linear formula,
which reads short near the far end -- the guard engaged late and the ball hit
the stopper. Do not give this module its own conversion again.
"""

from collections import deque

from hw import limits


class EndGuard:
    """Beyond soft_mm, tilt the beam fully back until the ball has turned around.

    "Turned around" = the reading moved inward by more than TURN_MM over the
    last TURN_SAMPLES samples (a 1-sample difference is too noisy), or the ball
    is back inside release_mm. Then control returns to the PID.
    """

    TURN_SAMPLES = 4
    TURN_MM = 3.0

    def __init__(self, u_limit, soft_mm=limits.BALL_SOFT_MM, release_mm=limits.BALL_RELEASE_MM):
        self.u_limit = u_limit
        self.soft_mm = soft_mm
        self.release_mm = release_mm
        self.side = 0           # +1 / -1 while engaged at that end, 0 otherwise
        self.hist = deque(maxlen=self.TURN_SAMPLES + 1)
        self.engaged_count = 0

    def apply(self, x_mm, u):
        """Return (u_out, engaged). x_mm must come from hw.tof.to_mm()."""
        self.hist.append(x_mm)
        if self.side == 0 and abs(x_mm) > self.soft_mm:
            self.side = 1 if x_mm > 0 else -1
            self.engaged_count += 1
        elif self.side:
            moved = self.hist[-1] - self.hist[0]
            if self.side * moved < -self.TURN_MM or abs(x_mm) < self.release_mm:
                self.side = 0
        if self.side:
            return -self.side * self.u_limit, True
        return u, False
