"""G transport, derived from Antonio's Modbus register layout and watchdog.

The real backend owns the serial client. Requests are queued through cooldowns,
and a write is acknowledged only when the Modbus response is not an error.
"""

from dataclasses import replace
from math import isfinite
import time

from .contracts import HandCommand, HandFeedback, fresh


def width_to_register(width):
    if not isfinite(width) or not 0.001 <= width <= 0.14:
        raise ValueError("Width outside 0.001..0.140 m")
    return 255 if width <= 0.001 + 1e-9 else max(0, min(255, int((1-width/0.14)*255)))


def command_registers(command, speed=64):
    if not 0 <= speed <= 255:
        raise ValueError("Speed must be in 0..255")
    return [0x0100 if command.stop else 0x0900, width_to_register(command.width_m),
            (speed << 8) | command.force_setting]


def decode_registers(registers, command, stamp_ns, frame_id, available=True, stopped=False):
    if len(registers) != 3 or any(type(x) is not int or not 0 <= x <= 65535 for x in registers):
        raise ValueError("Expected three valid 16-bit status registers")
    status = (registers[0] >> 8) & 255
    sta, obj, gto = (status >> 4) & 3, (status >> 6) & 3, (status >> 3) & 1
    fault, echo = (registers[1] >> 8) & 15, registers[1] & 255
    position, current = (registers[2] >> 8) & 255, registers[2] & 255
    requested = width_to_register(command.width_m)
    echo_ok = echo == requested
    ok = available and not stopped and sta == 3 and fault == 0
    holding = ok and gto == 1 and echo_ok and obj == 2
    return HandFeedback(stamp_ns, frame_id, ok, holding, stopped, .14*(1-position/255),
                        sta, obj, fault, current, echo, requested, command.width_m,
                        command.command_id, echo_ok, "" if ok else "Unavailable, stopped, or hardware fault")


class SimulatedHand:
    """Aperture/contact emulator, not a physical force or object simulation."""
    def __init__(self, frame_id="fr3_link0", object_width=.066, speed=.08):
        if not isfinite(object_width) or not 0 <= object_width <= .14 or not isfinite(speed) or speed <= 0:
            raise ValueError("Emulated width must be 0..0.140 m and speed must be positive")
        self.frame_id, self.object_width, self.speed = frame_id, object_width, speed
        self.width = .14
        self.command = HandCommand(0, 0, 0, .14)
        self.stopped = False
        self.last_ns = None

    def request(self, command, now_ns):
        if not fresh(command.stamp_ns, now_ns, 1.):
            return False
        if self.stopped and not command.stop:
            return False
        if command.command_id < self.command.command_id:
            return False
        self.command = command
        self.stopped = self.stopped or command.stop
        return True

    def poll(self, now_ns):
        dt = 0. if self.last_ns is None else max(0., (now_ns-self.last_ns)/1e9)
        self.last_ns = now_ns
        target = self.command.width_m
        closing = target <= .001 + 1e-9
        if closing:
            target = max(target, self.object_width)
        if not self.stopped and not self.command.stop:
            step = self.speed * dt
            self.width += max(-step, min(step, target-self.width))
        reached = abs(self.width-target) < 1e-6
        obj = 2 if closing and self.object_width > .03 and reached and not self.command.stop else (3 if reached else 0)
        return HandFeedback(now_ns, self.frame_id, not self.stopped, obj == 2, self.stopped,
                            self.width, 3, obj, 0, 0, width_to_register(self.command.width_m),
                            width_to_register(self.command.width_m), self.command.width_m,
                            self.command.command_id, True, "Simulated aperture and contact", True)

    def close(self):
        pass


class ModbusHand:
    def __init__(self, port="/dev/ttyUSB0", frame_id="fr3_link0", force=30, speed=64,
                 watchdog=1.0, cooldown=.1, client=None):
        if client is None:
            from pymodbus.client import ModbusSerialClient
            client = ModbusSerialClient(port=port, baudrate=115200, timeout=.1)
        self.client, self.frame_id = client, frame_id
        self.speed, self.watchdog, self.cooldown = speed, watchdog, cooldown
        self.command = HandCommand(0, 0, 0, .14, force)
        self.pending = None
        self.last_write_ns = 0
        self.last_good_ns = 0
        self.latched = self.stopped = False
        self.last_feedback = HandFeedback(frame_id=frame_id)
        try:
            if not self.client.connect():
                raise RuntimeError(f"Cannot connect to {port}")
            self._write([0, 0, 0])
            time.sleep(.5)
            self._write([0x0100, 0, 0])
            deadline = time.monotonic() + 10.
            while time.monotonic() < deadline:
                response = self.client.read_holding_registers(2000, count=1, device_id=9)
                if not response.isError() and ((response.registers[0] >> 12) & 3) == 3:
                    break
                time.sleep(.1)
            else:
                raise RuntimeError("Gripper activation not confirmed in 10 s")
            self._write(command_registers(self.command, self.speed))
        except Exception:
            self.client.close()
            raise

    def _write(self, registers):
        response = self.client.write_registers(1000, registers, device_id=9)
        if response is None or response.isError():
            raise RuntimeError("Modbus FC16 write rejected or not acknowledged")

    def request(self, command, now_ns):
        if command.simulated or not fresh(command.stamp_ns, now_ns, 1.0):
            return False
        if (self.latched or self.stopped) and not command.stop:
            return False
        if command.command_id < max(self.command.command_id, self.pending.command_id if self.pending else 0):
            return False
        # Duplicate retries are idempotent. A different command replaces pending work.
        if command.command_id == self.command.command_id:
            return True
        self.pending = command
        return True

    def poll(self, now_ns):
        error = ""
        if self.last_good_ns == 0:
            self.last_good_ns = now_ns
        if self.pending is not None:
            command = self.pending
            if not fresh(command.stamp_ns, now_ns, 1.):
                self.pending = None
            elif command.stop or now_ns-self.last_write_ns >= self.cooldown*1e9:
                try:
                    self._write(command_registers(command, self.speed))
                    self.command = command
                    self.stopped = self.stopped or command.stop
                    self.last_write_ns = now_ns
                    self.pending = None
                except Exception as exc:
                    error = str(exc)
        try:
            response = self.client.read_holding_registers(2000, count=3, device_id=9)
            if response is None or response.isError():
                raise RuntimeError("Modbus FC3 read failed")
            feedback = decode_registers(response.registers, self.command, now_ns, self.frame_id,
                                        available=not self.latched, stopped=self.stopped)
            self.last_good_ns = now_ns
            if feedback.activation != 3:
                self.latched = True
                feedback = replace(feedback, available=False, holding=False,
                                   reason="Activation lost; restart the gripper process")
            self.last_feedback = replace(feedback, reason=error or feedback.reason)
        except Exception as exc:
            if now_ns-self.last_good_ns > self.watchdog*1e9:
                self.latched = True
            self.last_feedback = replace(self.last_feedback, available=False, holding=False,
                    reason=f"{exc}; {'restart required' if self.latched else 'waiting for next poll'}")
        return self.last_feedback

    def close(self):
        self.client.close()
