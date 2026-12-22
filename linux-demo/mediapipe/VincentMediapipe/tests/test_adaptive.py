from test_arm_mirror import Rig, IdentityElbow, world, hide_wrist, COUNTS_PER_DEG as C


class AdaptiveTests(IdentityElbow):
    def rig(self, **opts):
        opts.setdefault("shoulder_down_deg", 15)   # these cases were written for a 15 deg cap
        return Rig(joints=(2, 3), speed_deg=90, range_deg=45, **opts).run(
            [world(45)] * 18
        )

    def test_compress_down_only(self):
        r = self.rig(adaptive_shoulder=True)
        r.c.floor[2] = 1950
        r.run([world(45, -20)] * 25)
        self.assertAlmostEqual(r.state[2], 1999, delta=1)
        r.run([world(45, 20)] * 25)
        self.assertAlmostEqual(r.state[2], 2048 + 20 * C, delta=1)

    def test_reverse_sign(self):
        r = self.rig(adaptive_shoulder=True, signs=(1, -1, 1, 1))
        r.run([world(45, 20)] * 25)
        self.assertAlmostEqual(r.state[2], 2048 - int(15 * C) / 2, delta=1)

    def test_no_amplification(self):
        r = self.rig(adaptive_shoulder=True, gains=(1, 0.1, 1, 1))
        r.run([world(45, -20)] * 25)
        self.assertAlmostEqual(r.state[2], 2048 - 2 * C, delta=1)

    def test_limit_and_stall_tighten(self):
        r = self.rig(adaptive_shoulder=True)
        r.run([world(45, -50)] * 25)
        self.assertGreaterEqual(r.state[2], r.c.floor[2])
        r.c.floor[2] = 2010
        r.run([world(45, -50)] * 15)
        self.assertEqual(r.state[2], 2010)

    def test_return(self):
        r = self.rig(soft_return=True)
        r.run([hide_wrist(world(45))] * 5)
        self.assertEqual(r.state[3], 2048)
        r.run([world(65, 15)])
        self.assertIn("elbow", r.c.returned_at)
        self.assertNotIn("shoulder", r.c.returned_at)
        self.assertLessEqual(abs(r.state[3] - 2048), int(30 * C * 0.07))
        r.run([world(65, 15)] * 20)
        self.assertAlmostEqual(r.state[3], 2048 + 20 * C, delta=2)

    def test_brief_drop(self):
        r = self.rig(soft_return=True)
        r.run([hide_wrist(world(45)), world(50)])
        self.assertFalse(r.c.returned_at)

    def test_long_drop(self):
        r = self.rig(soft_return=True)
        r.run([hide_wrist(world(45))] * 20 + [world(65)])
        self.assertIn("elbow", r.c.catching_up)

    def test_floor_cannot_loosen_cap(self):
        r = self.rig(shoulder_floor=1200)
        self.assertEqual(r.c.floor[2], 2048 - int(15 * C))

    def test_floor_blocks_invalid_start(self):
        with self.assertRaises(ValueError):
            self.rig(shoulder_floor=2050)

    def test_measured_floor_and_adaptation(self):
        r = self.rig(shoulder_floor=1963, adaptive_shoulder=True)
        r.run([world(45, -20)] * 30)
        self.assertAlmostEqual(r.state[2], 2048 - 85 / 2, delta=1)
        r.run([world(45, -55)] * 30)
        self.assertEqual(r.state[2], 1963)

    def test_floor_without_relative_shoulder(self):
        with self.assertRaises(ValueError):
            Rig(joints=(3,), shoulder_floor=900)
        with self.assertRaises(ValueError):
            self.rig(shoulder_floor=900, robot_zero={2: 2048, 3: 2048, 4: 2048})

    def test_speed_ramp_expires(self):
        r = self.rig(soft_return=True)
        r.run([hide_wrist(world(45))] * 5)
        r.run([world(85)] * 2)
        self.assertIn("elbow", r.c.returned_at)
        before = r.state[3]
        r.run([world(85)] * 3)
        self.assertGreater(r.state[3] - before, 3 * 30 * 0.07 * C)

    def test_lead_clamp_below_floor_stops_instead_of_tracking(self):
        r = self.rig(shoulder_floor=2048)
        r.state[2] = 2048 - 2 * r.c.max_step - 1
        r.run([world(45)])
        self.assertEqual(r.c.state, "STOPPED")
        self.assertEqual(r.c.goal[2], r.state[2])
        r.run([world(45)] * 20, key_at=0)
        self.assertEqual(r.c.state, "STOPPED")
