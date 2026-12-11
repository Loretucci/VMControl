#!/usr/bin/env python3
"""Fake Robotiq 2F-140 gripper on a serial port (Modbus RTU), for testing without hardware.

It answers the same registers as the real gripper (slave id 9):
  write 1000..1002 (FC16) : action request | reserved, reserved | rPR, rSP | rFR
  read  2000..2002 (FC3)  : gripper status | reserved, gFLT | rPR echo, gPO | gCU
Behaviour: activation takes --activation-time seconds (gSTA 1 -> 3), then gPO moves
toward rPR with a speed set by rSP. With --object-mm the fingers stop on a virtual
object at that opening and gOBJ = 2 (contact while closing). Position mapping is linear:
gPO 0 = 140 mm (open), 255 = 0 mm (closed).

The Modbus RTU slave is implemented directly on pyserial (only FC3 and FC16), so it does
not depend on the pymodbus server API, which changes between versions.

Usage (two terminals, outside Docker):
  socat -d -d pty,raw,echo=0,link=/tmp/ttyGRIPPER pty,raw,echo=0,link=/tmp/ttyFAKE
  python3 fake_robotiq.py --port /tmp/ttyFAKE --object-mm 50
Then start the gripper node on /tmp/ttyGRIPPER.
"""
import argparse
import math
import struct
import threading
import time

import serial

CMD_ADDR = 1000
STATUS_ADDR = 2000
WIDTH_MM = 140.0
SPEED_MIN_MM_S = 30.0
SPEED_MAX_MM_S = 250.0


def mm_to_pos(mm):
    return (1.0 - mm / WIDTH_MM) * 255.0


def pos_to_mm(pos):
    return WIDTH_MM * (1.0 - pos / 255.0)


def crc16(data: bytes) -> bytes:
    """Modbus RTU CRC16, returned little-endian as it goes on the wire."""
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return struct.pack("<H", crc)


class Registers:
    """Holding registers shared by the Modbus slave and the gripper model."""

    def __init__(self):
        self._regs = [0] * 65536
        self._lock = threading.Lock()

    def get(self, addr, count):
        with self._lock:
            return self._regs[addr:addr + count]

    def set(self, addr, values):
        with self._lock:
            self._regs[addr:addr + len(values)] = [v & 0xFFFF for v in values]


class ModbusRtuSlave:
    """Minimal Modbus RTU slave: FC3 (read holding registers) and FC16 (write multiple)."""

    def __init__(self, port, slave_id, regs):
        self.ser = serial.Serial(port, baudrate=115200, timeout=0.05)
        self.slave_id = slave_id
        self.regs = regs

    def _read_exact(self, n):
        data = self.ser.read(n)
        return data if len(data) == n else None

    def serve_forever(self):
        while True:
            head = self._read_exact(2)
            if head is None:
                continue
            dev, fc = head[0], head[1]
            if fc == 3:
                rest = self._read_exact(6)            # addr(2) count(2) crc(2)
            elif fc == 16:
                rest = self._read_exact(5)            # addr(2) qty(2) bytecount(1)
                if rest is not None:
                    more = self._read_exact(rest[4] + 2)   # data + crc
                    rest = None if more is None else rest + more
            else:
                self.ser.reset_input_buffer()         # unsupported function: drop
                continue
            if rest is None:
                self.ser.reset_input_buffer()
                continue

            frame = head + rest
            if crc16(frame[:-2]) != frame[-2:]:
                self.ser.reset_input_buffer()         # bad CRC: drop
                continue
            if dev != self.slave_id:
                continue                              # not for us: no reply

            addr, count = struct.unpack(">HH", frame[2:6])
            if fc == 3:
                values = self.regs.get(addr, count)
                body = bytes([dev, 3, 2 * count]) + struct.pack(f">{count}H", *values)
            else:
                values = struct.unpack(f">{count}H", frame[7:7 + 2 * count])
                self.regs.set(addr, values)
                body = bytes([dev, 16]) + struct.pack(">HH", addr, count)
            self.ser.write(body + crc16(body))


class FakeGripper:
    def __init__(self, regs, object_mm, activation_time):
        self.regs = regs
        self.obj_pos = None if object_mm is None else mm_to_pos(object_mm)
        self.activation_time = activation_time
        self.pos = 0.0          # gPO as float (0 = open)
        self.sta = 0            # gSTA: 0 reset, 1 activating, 3 activated
        self.obj = 0            # gOBJ: 0 moving, 1 contact opening, 2 contact closing, 3 at target
        self.cur = 0            # gCU
        self.t_act = None
        self.cmd = (0, 0, 0, 0, 0)

    def step(self, dt):
        r0, r1, r2 = self.regs.get(CMD_ADDR, 3)
        action = (r0 >> 8) & 0xFF
        r_act = action & 0x01
        r_gto = (action >> 3) & 0x01
        r_pr = r1 & 0xFF
        r_sp = (r2 >> 8) & 0xFF
        r_fr = r2 & 0xFF
        self.cmd = (r_act, r_gto, r_pr, r_sp, r_fr)

        if not r_act:
            # Reset: clear activation and status
            self.sta, self.obj, self.cur, self.t_act = 0, 0, 0, None
        elif self.sta != 3:
            # Activation in progress
            now = time.monotonic()
            if self.t_act is None:
                self.t_act, self.sta = now, 1
            elif now - self.t_act >= self.activation_time:
                self.sta, self.pos, self.obj = 3, 0.0, 3
        elif r_gto:
            self._move(r_pr, r_sp, r_fr, dt)

        status = (r_act | (r_gto << 3) | (self.sta << 4) | (self.obj << 6)) if r_act else 0
        gpo = int(round(self.pos))
        self.regs.set(STATUS_ADDR, [status << 8, (0 << 8) | r_pr, (gpo << 8) | self.cur])

    def _move(self, r_pr, r_sp, r_fr, dt):
        target = float(r_pr)
        stop_at = target
        # Closing past the virtual object: fingers stop on it
        if self.obj_pos is not None and target > self.obj_pos and self.pos <= self.obj_pos + 1e-6:
            stop_at = self.obj_pos

        speed_mm_s = SPEED_MIN_MM_S + (r_sp / 255.0) * (SPEED_MAX_MM_S - SPEED_MIN_MM_S)
        step = speed_mm_s * (255.0 / WIDTH_MM) * dt
        err = stop_at - self.pos
        if abs(err) <= step:
            self.pos = stop_at
            on_object = stop_at != target
            self.obj = 2 if on_object else 3
            # Current roughly proportional to the force request while squeezing
            self.cur = int(r_fr * 0.5) if on_object else 0
        else:
            self.pos += math.copysign(step, err)
            self.obj, self.cur = 0, 10


def run_sim(gripper, rate_hz, print_hz):
    dt = 1.0 / rate_hz
    last_print = 0.0
    while True:
        gripper.step(dt)
        now = time.monotonic()
        if now - last_print >= 1.0 / print_hz:
            last_print = now
            r_act, r_gto, r_pr, r_sp, r_fr = gripper.cmd
            print(
                f"rACT={r_act} rGTO={r_gto} rPR={r_pr:3d} rSP={r_sp:3d} rFR={r_fr:3d} | "
                f"gSTA={gripper.sta} gOBJ={gripper.obj} gPO={gripper.pos:5.1f} "
                f"({pos_to_mm(gripper.pos):5.1f} mm) gCU={gripper.cur}",
                flush=True,
            )
        time.sleep(dt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/tmp/ttyFAKE")
    ap.add_argument("--slave", type=int, default=9)
    ap.add_argument("--object-mm", type=float, default=None,
                    help="opening [mm] of a virtual object the fingers stop on (default: none)")
    ap.add_argument("--activation-time", type=float, default=1.0)
    ap.add_argument("--rate", type=float, default=100.0, help="simulation rate [Hz]")
    ap.add_argument("--print-rate", type=float, default=2.0, help="status print rate [Hz]")
    args = ap.parse_args()

    regs = Registers()
    gripper = FakeGripper(regs, args.object_mm, args.activation_time)
    threading.Thread(target=run_sim, args=(gripper, args.rate, args.print_rate), daemon=True).start()

    print(f"Fake Robotiq 2F-140 on {args.port}, slave {args.slave}, object: {args.object_mm} mm", flush=True)
    ModbusRtuSlave(args.port, args.slave, regs).serve_forever()


if __name__ == "__main__":
    main()
