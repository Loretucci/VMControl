"""Check register transactions with an injected serial client, never hardware."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from architecture.contracts import HandCommand
from architecture.hand_backend import ModbusHand, SimulatedHand, command_registers, decode_registers

T = 10_000_000_000


def response(registers=(), error=False):
    return SimpleNamespace(registers=list(registers), isError=lambda: error)


class Client:
    def __init__(self):
        self.writes = []
        self.read_error = self.write_error = self.closed = False

    def connect(self):
        return True

    def write_registers(self, address, registers, device_id):
        assert address == 1000 and device_id == 9
        self.writes.append(list(registers))
        return response(error=self.write_error)

    def read_holding_registers(self, address, count, device_id):
        assert address == 2000 and device_id == 9
        echo = self.writes[-1][1] & 255
        return response([0xF900] if count == 1 else [0xF900, echo, 20], self.read_error)

    def close(self):
        self.closed = True


class BackendTests(unittest.TestCase):
    def make_backend(self):
        client = Client()
        with patch("architecture.hand_backend.time.sleep"):
            backend = ModbusHand(client=client)
        return backend, client

    def test_register_mapping_and_closing_contact_requires_command_echo(self):
        cmd = HandCommand(T, 1, 2, .001, 30)
        self.assertEqual(command_registers(cmd), [0x0900, 255, (64 << 8) | 30])
        # STA=3, OBJ=2, GTO=1; echo=255, measured rPO=130, current=20.
        h = decode_registers([0xB900, 255, (130 << 8) | 20], cmd, T, "fr3_link0")
        self.assertTrue(h.holding)
        self.assertTrue(h.usable(T, .5))
        self.assertFalse(decode_registers([0xB900, 10, (130 << 8) | 20], cmd, T, "fr3_link0").holding)
        self.assertFalse(decode_registers([0x7900, 255, (130 << 8) | 20], cmd, T, "fr3_link0").holding)

    def test_cooldown_queues_latest_command_and_does_not_repeat_acknowledged_write(self):
        b, c = self.make_backend()
        first = HandCommand(T, 1, 1, .1)
        self.assertTrue(b.request(first, T))
        self.assertEqual(b.poll(T).command_id, 1)
        writes = len(c.writes)
        second = HandCommand(T+10_000_000, 2, 1, .001)
        b.request(second, second.stamp_ns)
        b.poll(second.stamp_ns)
        self.assertEqual(len(c.writes), writes)
        self.assertEqual(b.pending, second)
        self.assertEqual(b.poll(T+110_000_000).command_id, 2)
        self.assertIsNone(b.pending)
        b.request(replace(second, stamp_ns=T+500_000_000), T+500_000_000)
        b.poll(T+500_000_000)
        self.assertEqual(len(c.writes), writes+1)
        self.assertFalse(b.request(first, T+500_000_000))

    def test_failed_write_is_not_acknowledged_and_is_retried(self):
        b, c = self.make_backend()
        cmd = HandCommand(T, 3, 1, .001)
        c.write_error = True
        b.request(cmd, T)
        self.assertEqual(b.poll(T).command_id, 0)
        self.assertIsNotNone(b.pending)
        c.write_error = False
        self.assertEqual(b.poll(T+100_000_000).command_id, 3)

    def test_read_failure_preserves_original_stamp_and_watchdog_requires_restart(self):
        b, c = self.make_backend()
        good = b.poll(T)
        c.read_error = True
        lost = b.poll(T+100_000_000)
        self.assertFalse(lost.available)
        self.assertEqual(lost.stamp_ns, good.stamp_ns)
        self.assertFalse(b.latched)
        b.poll(T+1_100_000_000)
        self.assertTrue(b.latched)
        c.read_error = False
        self.assertFalse(b.poll(T+1_200_000_000).available)
        self.assertFalse(b.request(HandCommand(T+1_200_000_000, 2, 1, .001), T+1_200_000_000))

    def test_emulated_command_cannot_reach_real_backend(self):
        b, _ = self.make_backend()
        self.assertFalse(b.request(HandCommand(T, 2, 1, .001, simulated=True), T))

    def test_emulator_closes_on_object_and_stop_freezes_aperture(self):
        b = SimulatedHand()
        b.poll(T)
        b.request(HandCommand(T, 1, 1, .001), T)
        self.assertTrue(b.poll(T+1_000_000_000).holding)
        b.request(HandCommand(T+1_000_000_001, 2, 1, .11, stop=True), T+1_000_000_001)
        h = b.poll(T+2_000_000_000)
        self.assertEqual(h.width_m, .066)
        self.assertTrue(h.stopped)
        self.assertFalse(h.holding)


if __name__ == "__main__":
    unittest.main()
