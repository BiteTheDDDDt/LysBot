import unittest
from unittest.mock import patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import repeat


class RepeatDetectionTests(unittest.TestCase):
    def setUp(self):
        self.manager = repeat.RepeatManager()
        self.clock = self.enterContext(patch.object(repeat, "monotonic", return_value=1000.0))
        self.enterContext(patch.object(repeat.config, "enable_group_repeat", True))

    def say(self, uid, text="好耶", *, group=7, after=0):
        self.clock.return_value += after
        return self.manager.is_candidate(group, text, uid)

    def test_distinct_speakers_same_group_and_text(self):
        self.assertFalse(self.say(1))
        self.assertFalse(self.say(1))
        self.assertFalse(self.say(2))
        self.assertFalse(self.say(3, group=8))
        self.assertFalse(self.say(3, "好耶！"))
        self.assertTrue(self.say(3, " 好耶 "))
        self.manager.mark_checked(7, " 好耶 ")
        self.assertFalse(self.say(4))

    def test_speaker_window_slides_and_includes_exactly_sixty_seconds(self):
        self.assertFalse(self.say(1))
        self.assertFalse(self.say(2, after=30))
        self.assertFalse(self.say(3, after=31))
        self.assertTrue(self.say(4, after=29))

    def test_repeating_a_line_refreshes_only_that_speaker(self):
        self.assertFalse(self.say(1))
        self.assertFalse(self.say(1, after=55))
        self.assertFalse(self.say(2, after=5))
        self.assertTrue(self.say(3, after=5))

    def test_wave_persists_across_sliding_windows_until_a_gap(self):
        self.assertEqual([self.say(uid) for uid in (1, 2, 3)], [False, False, True])
        self.manager.mark_checked(7, "好耶")
        self.assertFalse(self.say(4, after=60))
        self.assertFalse(self.say(5, after=10))
        self.assertFalse(self.say(6, after=10))
        self.assertFalse(self.say(7, after=10))
        self.assertFalse(self.say(8, after=61))
        self.assertFalse(self.say(9))
        self.assertTrue(self.say(10))

    def test_cooldown_consumes_the_wave_and_leaves_other_groups_alone(self):
        self.manager.mark_attempted(7)
        self.assertEqual([self.say(uid, group=8) for uid in (1, 2, 3)], [False, False, True])
        self.assertFalse(self.say(1, after=599))
        self.assertFalse(self.say(2))
        self.assertFalse(self.say(3))
        self.assertFalse(self.say(4, after=1))
        self.assertEqual([self.say(uid, "新一轮") for uid in (1, 2, 3)], [False, False, True])

    def test_disabled_and_blank_messages_are_ignored(self):
        with patch.object(repeat.config, "enable_group_repeat", False):
            self.assertFalse(self.say(1))
        self.assertFalse(self.say(0))
        self.assertFalse(self.say(2))
        self.assertFalse(self.say(3))
        self.assertFalse(any(self.say(uid, "  ") for uid in (1, 2, 3)))
