import unittest

from controller import AcceptedFrame, step

FORWARD = bytes.fromhex("32000000")
TURN = bytes.fromhex("00000500")


class ControllerTest(unittest.TestCase):
    def test_each_choice_sees_the_latest_accepted_image(self):
        frames = [AcceptedFrame(tic, f"state-{tic}", f"image-{tic}".encode()) for tic in range(1020, 1023)]
        observed = []
        issued = []

        def choose(frame, labels):
            observed.append(frame.image)
            self.assertEqual(labels, ("FORWARD", "TURN_RIGHT"))
            return ("FORWARD", "TURN_RIGHT")[len(observed) - 1]

        def submit(parent, packet):
            issued.append((parent, packet))
            return frames[len(issued)]

        allowed = {"FORWARD": FORWARD, "TURN_RIGHT": TURN}
        next_frame = step(frames[0], allowed, choose, submit)
        self.assertEqual(step(next_frame, allowed, choose, submit), frames[2])
        self.assertEqual(observed, [frame.image for frame in frames[:2]])
        self.assertEqual(issued, [("state-1020", FORWARD), ("state-1021", TURN)])

    def test_invalid_output_submits_nothing(self):
        frame = AcceptedFrame(1020, "state-1020", b"image")

        def submit(*_):
            self.fail("Invalid reply reached the runner")

        for invalid in ("FORWARD TURN_RIGHT", "I choose FORWARD", "", None):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "exactly one"):
                step(frame, {"FORWARD": FORWARD}, lambda *_: invalid, submit)

    def test_stale_runner_response_is_rejected(self):
        frame = AcceptedFrame(1020, "state-1020", b"image")
        with self.assertRaisesRegex(ValueError, "next accepted frame"):
            step(frame, {"FORWARD": FORWARD}, lambda *_: "FORWARD", lambda *_: frame)


if __name__ == "__main__":
    unittest.main()
