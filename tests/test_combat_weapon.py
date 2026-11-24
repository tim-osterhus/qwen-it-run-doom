import json
import os
from pathlib import Path
import unittest

from runtime import combat_weapon as weapon


REPO = Path(__file__).resolve().parents[1]
STUDY = REPO.parent / "qwenpu-bonsai/work/stock-speed-study/stage5-portability/native4b/frontier/rethink/frame1000-stock-render/step4b"
NATIVE = Path(os.environ.get("TEMP", "/tmp")) / "qwenpu-fp-combat"
IMP_NATIVE = REPO.parent / "m3-native-fixture-20261124-sol/traced/1138-trace.native.log.gz"
IMP_TRACE_SHA = "443d20ab220822220faa29880779c107e3357a44500fb8871a866f98638a979f"


@unittest.skipUnless(STUDY.is_dir(), "Requires the existing Step 4B stock circuit source")
class CombatWeaponTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = weapon.WeaponGraph(STUDY)
        cls.carry = json.loads((REPO / weapon.stock_launcher.CARRY).read_bytes())

    def packet(self, fields):
        a, b = self.graph.packet(fields), self.graph.packet(fields, reverse=True)
        self.assertEqual(a.tobytes(), b.tobytes())
        return self.graph.decode(a)

    def entry(self, buttons=1):
        return weapon.carried_operands(self.carry, bytes((0, 0, 0, buttons)), shells=10, extralight=0)

    def test_live_attack_and_release_are_distinct_stock_packets(self):
        attack, release = self.packet(self.entry()), self.packet(self.entry(0))
        self.assertEqual((attack["weapon_state"], attack["weapon_tics"], attack["attackdown"]), (21, 3, 1))
        self.assertEqual((attack["actor_state"], attack["actor_tics"], attack["noise_alert"], attack["discharge"]), (154, 12, 1, 0))
        self.assertEqual((release["weapon_state"], release["weapon_tics"], release["attackdown"], release["ready_bob"]), (18, 1, 0, 1))
        self.assertEqual((release["shells"], attack["shells"]), (10, 10))
        abi = self.graph.abi()
        self.assertLessEqual(abi["ffn_rows"], abi["ffn_capacity"])
        self.assertEqual((abi["draft_count"], abi["positions"], len(abi["request"]["fields"])), (4, 4, 13))

    def test_fault_rows_reject_unsupported_ingress(self):
        for delta in ({"buttons": 2}, {"shells": 0}, {"health": 0}, {"readyweapon": 1},
                      {"weapon_tics": 2}, {"weapon_state": 22}, {"attackdown": 1},
                      {"actor_state": 154}, {"flash_state_plus_1": 31}):
            with self.subTest(delta=delta), self.assertRaisesRegex(ValueError, "outside the admitted"):
                self.packet(self.entry() | delta)

    def test_countdown_and_discharge_keep_their_source_order(self):
        state = self.entry() | {"buttons": 0, "attackdown": 1, "weapon_state": 21, "actor_state": 154, "actor_tics": 11}
        for timer, expected in ((3, 2), (2, 1)):
            out = self.packet(state | {"weapon_tics": timer})
            self.assertEqual((out["weapon_state"], out["weapon_tics"], out["discharge"]), (21, expected, 0))
            self.assertEqual(self.graph.events(out), [])
        out = self.packet(state | {"weapon_tics": 1})
        self.assertEqual((out["weapon_state"], out["weapon_tics"], out["flash_state_plus_1"], out["flash_tics"]), (22, 7, 31, 3))
        self.assertEqual((out["shells"], out["extralight"], out["actor_state"], out["actor_tics"], out["discharge"]), (9, 1, 155, 6, 1))
        self.assertEqual([row[2] for row in self.graph.events(out)], [0, 0, 1, 1])

    def test_rejects_changed_physical_packet(self):
        packet = self.graph.packet(self.entry())
        for channel, value in ((len(weapon.OUTPUTS), 0), (len(weapon.OUTPUTS) + 1, 1), (0, 1 / 256), (1, 0.1)):
            changed = packet.copy()
            changed[channel] = value
            with self.subTest(channel=channel), self.assertRaises(ValueError):
                self.graph.decode(changed)

    def test_ready_accepts_the_source_idle_and_all_run_states(self):
        states = self.graph.states
        for name in ("S_PLAY", *(f"S_PLAY_RUN{i}" for i in range(1, 5))):
            actor = states[name]
            for buttons in (0, 1):
                with self.subTest(state=name, buttons=buttons):
                    raw = self.entry(buttons) | {"actor_state": actor["id"], "actor_tics": actor["tics"]}
                    out = self.packet(raw)
                    expected = states["S_PLAY_ATK1"] if buttons else actor
                    self.assertEqual((out["actor_state"], out["actor_tics"]), (expected["id"], expected["tics"]))
                    self.assertEqual((out["noise_alert"], out["ready_bob"]), (buttons, 1 - buttons))
        wire = self.graph.abi()
        standby = self.entry(0) | {"actor_state": states["S_PLAY"]["id"], "actor_tics": -1}
        self.assertEqual(self.graph.encode_feedback(standby)[wire["entry_lanes"][-1]] / wire["raw_gain"], 255)
        for delta in ({"actor_state": states["S_PLAY_RUN1"]["id"]}, {"actor_tics": 1}):
            with self.subTest(delta=delta), self.assertRaisesRegex(ValueError, "outside the admitted"):
                self.packet(standby | delta)

    def test_flash_decay_accepts_empty_ammo_and_preserves_ticker_actor_state(self):
        state = self.entry(0) | {"attackdown": 1, "weapon_state": 22, "weapon_tics": 5, "flash_state_plus_1": 31,
                                 "flash_tics": 1, "shells": 0, "extralight": 1, "actor_state": 156, "actor_tics": 3}
        out = self.packet(state)
        self.assertEqual((out["weapon_tics"], out["flash_state_plus_1"], out["flash_tics"], out["extralight"]), (4, 32, 3, 2))
        self.assertEqual((out["actor_state"], out["actor_tics"], out["shells"], out["discharge"]), (156, 3, 0, 0))
        self.assertEqual(self.graph.events(out), [["B4_PSPRITE_ENTRY", 1, 1, 31], ["B4_PSPRITE_ACTION", 1, 1, 31]])
        for delta in ({"weapon_tics": 4}, {"flash_tics": 0}, {"extralight": 2}, {"flash_state_plus_1": 32}):
            with self.subTest(delta=delta), self.assertRaisesRegex(ValueError, "outside the admitted"):
                self.packet(state | delta)

    @unittest.skipUnless(IMP_NATIVE.is_file(), "Requires the retained continuous imp-route trace")
    def test_native_idle_attack_through_flash_expiry(self):
        entry = self.entry() | {"health": 67, "actor_state": 149, "actor_tics": -1}
        external = [{"actor_state": state, "actor_tics": tics, "health": health} for state, tics, health in
                    ((154, 11, 67), (154, 10, 67), (154, 9, 67), (155, 5, 67), (156, 4, 59), (156, 3, 59),
                     (156, 2, 59), (156, 1, 59), (157, 4, 59))]
        frames, idle = weapon.compare_diagnostic(self.graph, IMP_NATIVE, IMP_TRACE_SHA, entry, external)
        self.assertEqual([frame["tic"] for frame in frames], list(range(1140, 1150)))
        self.assertEqual((idle["output"]["actor_tics"], frames[0]["output"]["actor_tics"]), (-1, 12))
        self.assertEqual([frame["tic"] for frame in frames if frame["output"]["discharge"]], [1143])
        self.assertEqual((frames[-1]["output"]["flash_tics"], frames[-1]["output"]["extralight"]), (0, 0))

    @unittest.skipUnless((NATIVE / "shoot/native-build.json").is_file(), "Requires retained native shotgun captures")
    def test_exact_native_transitions_and_carried_psprites(self):
        for name in ("shoot", "shoot-yaw", "shoot-two"):
            with self.subTest(name=name):
                report = weapon.qualify(self.graph, self.carry, NATIVE / name)
                self.assertEqual([frame["tic"] for frame in report["frames"]], [1021, 1022, 1023, 1024])
                self.assertEqual(report["ffn_accumulation_orders"], 2)


if __name__ == "__main__":
    unittest.main()
